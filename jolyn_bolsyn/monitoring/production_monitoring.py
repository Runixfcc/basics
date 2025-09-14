import logging
import time
import json
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
import threading
from collections import defaultdict, deque
import psutil
import torch
import numpy as np
from contextlib import contextmanager
import warnings
import traceback
import smtplib
from email.mime.text import MimeText
from email.mime.multipart import MimeMultipart
import requests
from functools import wraps
import pickle
import gzip
from concurrent.futures import ThreadPoolExecutor
import queue
import signal
import sys
import os

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('production_system.log')
    ]
)
logger = logging.getLogger(__name__)

class AlertLevel(Enum):
    """Alert severity levels"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

class MetricType(Enum):
    """Types of metrics"""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    TIMER = "timer"

@dataclass
class Metric:
    """Individual metric data point"""
    name: str
    value: Union[int, float]
    metric_type: MetricType
    timestamp: datetime = field(default_factory=datetime.now)
    tags: Dict[str, str] = field(default_factory=dict)
    unit: str = ""
    description: str = ""

@dataclass
class Alert:
    """Alert configuration and data"""
    name: str
    level: AlertLevel
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    metric_name: Optional[str] = None
    threshold: Optional[float] = None
    current_value: Optional[float] = None
    tags: Dict[str, str] = field(default_factory=dict)
    resolved: bool = False
    resolved_at: Optional[datetime] = None

@dataclass
class PerformanceStats:
    """Performance statistics"""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    average_response_time: float = 0.0
    min_response_time: float = float('inf')
    max_response_time: float = 0.0
    p95_response_time: float = 0.0
    p99_response_time: float = 0.0
    requests_per_second: float = 0.0
    error_rate: float = 0.0
    
    def update_response_time(self, response_time: float):
        """Update response time statistics"""
        self.min_response_time = min(self.min_response_time, response_time)
        self.max_response_time = max(self.max_response_time, response_time)

@dataclass
class SystemHealth:
    """System health metrics"""
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    disk_usage: float = 0.0
    gpu_usage: float = 0.0
    gpu_memory_usage: float = 0.0
    network_io: Dict[str, float] = field(default_factory=dict)
    disk_io: Dict[str, float] = field(default_factory=dict)
    load_average: List[float] = field(default_factory=list)
    uptime: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)

class MetricsCollector:
    """Collects and manages system metrics"""
    
    def __init__(self, max_history: int = 10000):
        self.metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=max_history))
        self.counters: Dict[str, float] = defaultdict(float)
        self.gauges: Dict[str, float] = defaultdict(float)
        self.histograms: Dict[str, List[float]] = defaultdict(list)
        self.timers: Dict[str, List[float]] = defaultdict(list)
        self.lock = threading.RLock()
        
        # Performance tracking
        self.response_times = deque(maxlen=1000)
        self.request_timestamps = deque(maxlen=1000)
        self.error_count = 0
        self.total_requests = 0
        
        # System monitoring
        self.system_stats = SystemHealth()
        self.start_time = time.time()
    
    def record_metric(self, metric: Metric):
        """Record a metric"""
        with self.lock:
            self.metrics[metric.name].append(metric)
            
            if metric.metric_type == MetricType.COUNTER:
                self.counters[metric.name] += metric.value
            elif metric.metric_type == MetricType.GAUGE:
                self.gauges[metric.name] = metric.value
            elif metric.metric_type == MetricType.HISTOGRAM:
                self.histograms[metric.name].append(metric.value)
            elif metric.metric_type == MetricType.TIMER:
                self.timers[metric.name].append(metric.value)
    
    def increment_counter(self, name: str, value: float = 1.0, tags: Dict[str, str] = None):
        """Increment a counter metric"""
        metric = Metric(
            name=name,
            value=value,
            metric_type=MetricType.COUNTER,
            tags=tags or {}
        )
        self.record_metric(metric)
    
    def set_gauge(self, name: str, value: float, tags: Dict[str, str] = None):
        """Set a gauge metric"""
        metric = Metric(
            name=name,
            value=value,
            metric_type=MetricType.GAUGE,
            tags=tags or {}
        )
        self.record_metric(metric)
    
    def record_histogram(self, name: str, value: float, tags: Dict[str, str] = None):
        """Record a histogram value"""
        metric = Metric(
            name=name,
            value=value,
            metric_type=MetricType.HISTOGRAM,
            tags=tags or {}
        )
        self.record_metric(metric)
    
    def record_timer(self, name: str, duration: float, tags: Dict[str, str] = None):
        """Record a timer value"""
        metric = Metric(
            name=name,
            value=duration,
            metric_type=MetricType.TIMER,
            tags=tags or {},
            unit="seconds"
        )
        self.record_metric(metric)
    
    def get_metric_stats(self, name: str) -> Dict[str, Any]:
        """Get statistics for a metric"""
        with self.lock:
            if name not in self.metrics:
                return {}
            
            values = [m.value for m in self.metrics[name]]
            if not values:
                return {}
            
            return {
                'count': len(values),
                'min': min(values),
                'max': max(values),
                'mean': np.mean(values),
                'median': np.median(values),
                'std': np.std(values),
                'p95': np.percentile(values, 95),
                'p99': np.percentile(values, 99),
                'latest': values[-1] if values else None
            }
    
    def record_request(self, response_time: float, success: bool = True):
        """Record API request metrics"""
        with self.lock:
            self.total_requests += 1
            self.response_times.append(response_time)
            self.request_timestamps.append(time.time())
            
            if not success:
                self.error_count += 1
            
            # Record metrics
            self.record_timer('api_response_time', response_time)
            self.increment_counter('api_requests_total')
            if not success:
                self.increment_counter('api_errors_total')
    
    def get_performance_stats(self) -> PerformanceStats:
        """Get current performance statistics"""
        with self.lock:
            stats = PerformanceStats()
            stats.total_requests = self.total_requests
            stats.failed_requests = self.error_count
            stats.successful_requests = self.total_requests - self.error_count
            
            if self.response_times:
                response_times = list(self.response_times)
                stats.average_response_time = np.mean(response_times)
                stats.min_response_time = min(response_times)
                stats.max_response_time = max(response_times)
                stats.p95_response_time = np.percentile(response_times, 95)
                stats.p99_response_time = np.percentile(response_times, 99)
            
            # Calculate requests per second (last minute)
            current_time = time.time()
            recent_requests = [t for t in self.request_timestamps if current_time - t <= 60]
            stats.requests_per_second = len(recent_requests) / 60.0
            
            # Calculate error rate
            if self.total_requests > 0:
                stats.error_rate = self.error_count / self.total_requests
            
            return stats
    
    def collect_system_metrics(self):
        """Collect system health metrics"""
        try:
            # CPU usage
            self.system_stats.cpu_usage = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            self.system_stats.memory_usage = memory.percent
            
            # Disk usage
            disk = psutil.disk_usage('/')
            self.system_stats.disk_usage = disk.percent
            
            # Load average (Unix-like systems)
            try:
                self.system_stats.load_average = list(psutil.getloadavg())
            except AttributeError:
                # Windows doesn't have load average
                pass
            
            # Network I/O
            net_io = psutil.net_io_counters()
            self.system_stats.network_io = {
                'bytes_sent': net_io.bytes_sent,
                'bytes_recv': net_io.bytes_recv,
                'packets_sent': net_io.packets_sent,
                'packets_recv': net_io.packets_recv
            }
            
            # Disk I/O
            disk_io = psutil.disk_io_counters()
            if disk_io:
                self.system_stats.disk_io = {
                    'read_bytes': disk_io.read_bytes,
                    'write_bytes': disk_io.write_bytes,
                    'read_count': disk_io.read_count,
                    'write_count': disk_io.write_count
                }
            
            # GPU metrics (if available)
            if torch.cuda.is_available():
                self.system_stats.gpu_usage = torch.cuda.utilization()
                memory_info = torch.cuda.memory_stats()
                total_memory = torch.cuda.get_device_properties(0).total_memory
                used_memory = memory_info.get('allocated_bytes.all.current', 0)
                self.system_stats.gpu_memory_usage = (used_memory / total_memory) * 100
            
            # Uptime
            self.system_stats.uptime = time.time() - self.start_time
            self.system_stats.timestamp = datetime.now()
            
            # Record as metrics
            self.set_gauge('system_cpu_usage', self.system_stats.cpu_usage)
            self.set_gauge('system_memory_usage', self.system_stats.memory_usage)
            self.set_gauge('system_disk_usage', self.system_stats.disk_usage)
            self.set_gauge('system_gpu_usage', self.system_stats.gpu_usage)
            self.set_gauge('system_gpu_memory_usage', self.system_stats.gpu_memory_usage)
            self.set_gauge('system_uptime', self.system_stats.uptime)
            
        except Exception as e:
            logger.error(f"Failed to collect system metrics: {e}")

class AlertManager:
    """Manages alerts and notifications"""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics_collector = metrics_collector
        self.alerts: List[Alert] = []
        self.alert_rules: Dict[str, Dict[str, Any]] = {}
        self.notification_channels: List[Callable] = []
        self.lock = threading.RLock()
        
        # Default alert rules
        self.setup_default_rules()
    
    def setup_default_rules(self):
        """Setup default alerting rules"""
        self.add_alert_rule(
            name="high_cpu_usage",
            metric_name="system_cpu_usage",
            threshold=80.0,
            comparison="greater",
            level=AlertLevel.WARNING,
            message="High CPU usage detected: {value}%"
        )
        
        self.add_alert_rule(
            name="high_memory_usage",
            metric_name="system_memory_usage",
            threshold=85.0,
            comparison="greater",
            level=AlertLevel.WARNING,
            message="High memory usage detected: {value}%"
        )
        
        self.add_alert_rule(
            name="high_error_rate",
            metric_name="api_error_rate",
            threshold=0.05,  # 5%
            comparison="greater",
            level=AlertLevel.ERROR,
            message="High API error rate detected: {value}%"
        )
        
        self.add_alert_rule(
            name="slow_response_time",
            metric_name="api_response_time_p95",
            threshold=2.0,  # 2 seconds
            comparison="greater",
            level=AlertLevel.WARNING,
            message="Slow API response time detected: {value}s (P95)"
        )
    
    def add_alert_rule(self, name: str, metric_name: str, threshold: float, 
                      comparison: str, level: AlertLevel, message: str):
        """Add an alert rule"""
        self.alert_rules[name] = {
            'metric_name': metric_name,
            'threshold': threshold,
            'comparison': comparison,
            'level': level,
            'message': message,
            'enabled': True,
            'last_triggered': None
        }
    
    def add_notification_channel(self, channel: Callable):
        """Add a notification channel"""
        self.notification_channels.append(channel)
    
    def check_alerts(self):
        """Check all alert rules"""
        with self.lock:
            for rule_name, rule in self.alert_rules.items():
                if not rule['enabled']:
                    continue
                
                try:
                    self._check_single_rule(rule_name, rule)
                except Exception as e:
                    logger.error(f"Error checking alert rule {rule_name}: {e}")
    
    def _check_single_rule(self, rule_name: str, rule: Dict[str, Any]):
        """Check a single alert rule"""
        metric_name = rule['metric_name']
        threshold = rule['threshold']
        comparison = rule['comparison']
        
        # Get current metric value
        if metric_name == 'api_error_rate':
            stats = self.metrics_collector.get_performance_stats()
            current_value = stats.error_rate
        elif metric_name == 'api_response_time_p95':
            stats = self.metrics_collector.get_performance_stats()
            current_value = stats.p95_response_time
        else:
            metric_stats = self.metrics_collector.get_metric_stats(metric_name)
            current_value = metric_stats.get('latest')
        
        if current_value is None:
            return
        
        # Check threshold
        triggered = False
        if comparison == 'greater':
            triggered = current_value > threshold
        elif comparison == 'less':
            triggered = current_value < threshold
        elif comparison == 'equal':
            triggered = abs(current_value - threshold) < 1e-6
        
        if triggered:
            # Check if we should trigger (avoid spam)
            last_triggered = rule.get('last_triggered')
            if last_triggered is None or (datetime.now() - last_triggered).seconds > 300:  # 5 minutes
                self._trigger_alert(rule_name, rule, current_value)
                rule['last_triggered'] = datetime.now()
    
    def _trigger_alert(self, rule_name: str, rule: Dict[str, Any], current_value: float):
        """Trigger an alert"""
        alert = Alert(
            name=rule_name,
            level=rule['level'],
            message=rule['message'].format(value=current_value),
            metric_name=rule['metric_name'],
            threshold=rule['threshold'],
            current_value=current_value
        )
        
        self.alerts.append(alert)
        logger.warning(f"Alert triggered: {alert.name} - {alert.message}")
        
        # Send notifications
        for channel in self.notification_channels:
            try:
                channel(alert)
            except Exception as e:
                logger.error(f"Failed to send notification: {e}")
    
    def get_active_alerts(self) -> List[Alert]:
        """Get all active (unresolved) alerts"""
        return [alert for alert in self.alerts if not alert.resolved]
    
    def resolve_alert(self, alert_name: str):
        """Resolve an alert"""
        for alert in self.alerts:
            if alert.name == alert_name and not alert.resolved:
                alert.resolved = True
                alert.resolved_at = datetime.now()
                logger.info(f"Alert resolved: {alert_name}")
                break

class PerformanceProfiler:
    """Performance profiling and analysis"""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics_collector = metrics_collector
        self.profiles: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.active_profiles: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.RLock()
    
    @contextmanager
    def profile(self, name: str, tags: Dict[str, str] = None):
        """Context manager for profiling code blocks"""
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss
        
        profile_data = {
            'name': name,
            'start_time': start_time,
            'start_memory': start_memory,
            'tags': tags or {}
        }
        
        with self.lock:
            self.active_profiles[name] = profile_data
        
        try:
            yield profile_data
        finally:
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss
            
            duration = end_time - start_time
            memory_delta = end_memory - start_memory
            
            profile_data.update({
                'end_time': end_time,
                'duration': duration,
                'memory_delta': memory_delta,
                'end_memory': end_memory
            })
            
            with self.lock:
                self.profiles[name].append(profile_data)
                if name in self.active_profiles:
                    del self.active_profiles[name]
            
            # Record metrics
            self.metrics_collector.record_timer(f'profile_{name}_duration', duration, tags)
            self.metrics_collector.record_histogram(f'profile_{name}_memory', memory_delta, tags)
    
    def get_profile_stats(self, name: str) -> Dict[str, Any]:
        """Get profiling statistics for a named profile"""
        with self.lock:
            if name not in self.profiles:
                return {}
            
            profiles = self.profiles[name]
            durations = [p['duration'] for p in profiles]
            memory_deltas = [p['memory_delta'] for p in profiles]
            
            return {
                'count': len(profiles),
                'duration_stats': {
                    'min': min(durations),
                    'max': max(durations),
                    'mean': np.mean(durations),
                    'median': np.median(durations),
                    'p95': np.percentile(durations, 95),
                    'p99': np.percentile(durations, 99)
                },
                'memory_stats': {
                    'min': min(memory_deltas),
                    'max': max(memory_deltas),
                    'mean': np.mean(memory_deltas),
                    'median': np.median(memory_deltas)
                },
                'latest_profile': profiles[-1] if profiles else None
            }

class ProductionMonitor:
    """Main monitoring system"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.metrics_collector = MetricsCollector()
        self.alert_manager = AlertManager(self.metrics_collector)
        self.profiler = PerformanceProfiler(self.metrics_collector)
        
        self.running = False
        self.monitor_thread = None
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Setup notification channels
        self._setup_notifications()
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _setup_notifications(self):
        """Setup notification channels"""
        # Email notifications
        if self.config.get('email_notifications'):
            self.alert_manager.add_notification_channel(self._send_email_alert)
        
        # Webhook notifications
        if self.config.get('webhook_url'):
            self.alert_manager.add_notification_channel(self._send_webhook_alert)
        
        # Log notifications (always enabled)
        self.alert_manager.add_notification_channel(self._log_alert)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"Received signal {signum}, shutting down...")
        self.stop()
        sys.exit(0)
    
    def start(self):
        """Start the monitoring system"""
        if self.running:
            logger.warning("Monitor is already running")
            return
        
        self.running = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        
        logger.info("Production monitoring started")
    
    def stop(self):
        """Stop the monitoring system"""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        
        self.executor.shutdown(wait=True)
        logger.info("Production monitoring stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.running:
            try:
                # Collect system metrics
                self.metrics_collector.collect_system_metrics()
                
                # Check alerts
                self.alert_manager.check_alerts()
                
                # Sleep for monitoring interval
                time.sleep(self.config.get('monitor_interval', 30))
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(5)
    
    def _send_email_alert(self, alert: Alert):
        """Send email alert"""
        try:
            email_config = self.config.get('email_notifications', {})
            
            msg = MimeMultipart()
            msg['From'] = email_config.get('from_email')
            msg['To'] = ', '.join(email_config.get('to_emails', []))
            msg['Subject'] = f"[{alert.level.value.upper()}] {alert.name}"
            
            body = f"""
            Alert: {alert.name}
            Level: {alert.level.value}
            Message: {alert.message}
            Timestamp: {alert.timestamp}
            
            Metric: {alert.metric_name}
            Threshold: {alert.threshold}
            Current Value: {alert.current_value}
            """
            
            msg.attach(MimeText(body, 'plain'))
            
            server = smtplib.SMTP(email_config.get('smtp_server'), email_config.get('smtp_port', 587))
            server.starttls()
            server.login(email_config.get('username'), email_config.get('password'))
            server.send_message(msg)
            server.quit()
            
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
    
    def _send_webhook_alert(self, alert: Alert):
        """Send webhook alert"""
        try:
            webhook_url = self.config.get('webhook_url')
            payload = {
                'alert_name': alert.name,
                'level': alert.level.value,
                'message': alert.message,
                'timestamp': alert.timestamp.isoformat(),
                'metric_name': alert.metric_name,
                'threshold': alert.threshold,
                'current_value': alert.current_value,
                'tags': alert.tags
            }
            
            response = requests.post(webhook_url, json=payload, timeout=10)
            response.raise_for_status()
            
        except Exception as e:
            logger.error(f"Failed to send webhook alert: {e}")
    
    def _log_alert(self, alert: Alert):
        """Log alert to file"""
        alert_log = {
            'timestamp': alert.timestamp.isoformat(),
            'name': alert.name,
            'level': alert.level.value,
            'message': alert.message,
            'metric_name': alert.metric_name,
            'threshold': alert.threshold,
            'current_value': alert.current_value,
            'tags': alert.tags
        }
        
        # Write to alerts log file
        with open('alerts.log', 'a') as f:
            f.write(json.dumps(alert_log) + '\n')
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get overall system health status"""
        performance_stats = self.metrics_collector.get_performance_stats()
        system_stats = self.metrics_collector.system_stats
        active_alerts = self.alert_manager.get_active_alerts()
        
        # Determine overall health
        health_score = 100
        if system_stats.cpu_usage > 80:
            health_score -= 20
        if system_stats.memory_usage > 85:
            health_score -= 20
        if performance_stats.error_rate > 0.05:
            health_score -= 30
        if performance_stats.p95_response_time > 2.0:
            health_score -= 15
        
        health_status = "healthy"
        if health_score < 50:
            health_status = "critical"
        elif health_score < 70:
            health_status = "degraded"
        elif health_score < 90:
            health_status = "warning"
        
        return {
            'status': health_status,
            'health_score': max(0, health_score),
            'timestamp': datetime.now().isoformat(),
            'performance': asdict(performance_stats),
            'system': asdict(system_stats),
            'active_alerts': len(active_alerts),
            'alerts': [asdict(alert) for alert in active_alerts[-5:]]  # Last 5 alerts
        }
    
    def export_metrics(self, format: str = 'json') -> str:
        """Export metrics in specified format"""
        metrics_data = {
            'timestamp': datetime.now().isoformat(),
            'performance': asdict(self.metrics_collector.get_performance_stats()),
            'system': asdict(self.metrics_collector.system_stats),
            'counters': dict(self.metrics_collector.counters),
            'gauges': dict(self.metrics_collector.gauges),
            'alerts': [asdict(alert) for alert in self.alert_manager.alerts[-10:]]  # Last 10 alerts
        }
        
        if format == 'json':
            return json.dumps(metrics_data, indent=2, default=str)
        else:
            raise ValueError(f"Unsupported export format: {format}")

# Decorators for monitoring
def monitor_performance(monitor: ProductionMonitor, name: str = None):
    """Decorator to monitor function performance"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            func_name = name or f"{func.__module__}.{func.__name__}"
            
            start_time = time.time()
            success = True
            error = None
            
            try:
                with monitor.profiler.profile(func_name):
                    result = func(*args, **kwargs)
                return result
            except Exception as e:
                success = False
                error = str(e)
                raise
            finally:
                duration = time.time() - start_time
                monitor.metrics_collector.record_request(duration, success)
                
                if error:
                    monitor.metrics_collector.increment_counter(
                        f'function_errors_{func_name}',
                        tags={'error': error}
                    )
        
        return wrapper
    return decorator

# Example usage and configuration
if __name__ == "__main__":
    # Configuration
    config = {
        'monitor_interval': 30,  # seconds
        'email_notifications': {
            'smtp_server': 'smtp.gmail.com',
            'smtp_port': 587,
            'username': 'your-email@gmail.com',
            'password': 'your-app-password',
            'from_email': 'your-email@gmail.com',
            'to_emails': ['admin@company.com']
        },
        'webhook_url': 'https://hooks.slack.com/services/YOUR/SLACK/WEBHOOK'
    }
    
    # Initialize and start monitoring
    monitor = ProductionMonitor(config)
    monitor.start()
    
    # Example of using the monitor
    @monitor_performance(monitor, "example_function")
    def example_function():
        time.sleep(0.1)  # Simulate work
        return "result"
    
    try:
        # Run some example operations
        for i in range(10):
            result = example_function()
            time.sleep(1)
        
        # Get health status
        health = monitor.get_health_status()
        print(f"System health: {health['status']} (score: {health['health_score']})")
        
        # Export metrics
        metrics_json = monitor.export_metrics()
        print("Metrics exported successfully")
        
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        monitor.stop()