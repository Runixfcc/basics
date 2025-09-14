"use client"

import type React from "react"
import { useState, useEffect, useRef } from "react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import {
  Upload,
  Clock,
  Target,
  Award,
  Car,
  Shield,
  Palette,
  Calendar,
  CheckCircle,
  ArrowDown,
  Play,
  Eye,
  Settings,
  Cpu,
} from "lucide-react"

const TypewriterText = ({
  text,
  speed = 100,
  className = "",
}: { text: string; speed?: number; className?: string }) => {
  const [displayText, setDisplayText] = useState("")
  const [currentIndex, setCurrentIndex] = useState(0)

  useEffect(() => {
    if (currentIndex < text.length) {
      const timeout = setTimeout(() => {
        setDisplayText((prev) => prev + text[currentIndex])
        setCurrentIndex((prev) => prev + 1)
      }, speed)
      return () => clearTimeout(timeout)
    }
  }, [currentIndex, text, speed])

  return (
    <span
      className={`${className} ${currentIndex < text.length ? "border-r-2 border-jolyn-accent animate-pulse" : ""}`}
    >
      {displayText}
    </span>
  )
}

const InteractiveCar = ({ isScanning = false, className = "" }: { isScanning?: boolean; className?: string }) => {
  const [isHovered, setIsHovered] = useState(false)
  const [isRotating, setIsRotating] = useState(false)

  return (
    <div
      className={`relative ${className}`}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
      onClick={() => setIsRotating(!isRotating)}
    >
      <div className={`car-interactive ${isScanning ? "car-scanning" : ""} ${isRotating ? "car-3d" : ""}`}>
        <svg width="200" height="120" viewBox="0 0 200 120" className="text-jolyn-accent" fill="currentColor">
          {/* Car body */}
          <rect x="20" y="60" width="160" height="40" rx="8" />
          {/* Car roof */}
          <rect x="50" y="40" width="100" height="30" rx="6" />
          {/* Windows */}
          <rect x="55" y="45" width="25" height="20" rx="2" fill="rgba(132, 226, 150, 0.3)" />
          <rect x="85" y="45" width="30" height="20" rx="2" fill="rgba(132, 226, 150, 0.3)" />
          <rect x="120" y="45" width="25" height="20" rx="2" fill="rgba(132, 226, 150, 0.3)" />
          {/* Wheels */}
          <circle cx="50" cy="100" r="15" fill="currentColor" />
          <circle cx="150" cy="100" r="15" fill="currentColor" />
          <circle cx="50" cy="100" r="8" fill="rgba(0, 16, 11, 1)" />
          <circle cx="150" cy="100" r="8" fill="rgba(0, 16, 11, 1)" />
          {/* Headlights */}
          <circle cx="185" cy="70" r="6" fill="rgba(132, 226, 150, 0.8)" />
          <circle cx="185" cy="90" r="6" fill="rgba(132, 226, 150, 0.8)" />
          {/* Analysis points */}
          {isHovered && (
            <>
              <circle cx="60" cy="50" r="3" fill="#ff6b6b" className="animate-pulse" />
              <circle cx="100" cy="45" r="3" fill="#4ecdc4" className="animate-pulse" />
              <circle cx="140" cy="50" r="3" fill="#45b7d1" className="animate-pulse" />
              <circle cx="100" cy="80" r="3" fill="#96ceb4" className="animate-pulse" />
            </>
          )}
        </svg>
      </div>
      {isHovered && (
        <div className="absolute -top-8 left-1/2 transform -translate-x-1/2 text-xs text-jolyn-accent bg-black/80 px-2 py-1 rounded">
          Нажмите для поворота
        </div>
      )}
    </div>
  )
}

export default function JolynBolsynLanding() {
  const [isVisible, setIsVisible] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [analysisComplete, setAnalysisComplete] = useState(false)
  const [scrollElements, setScrollElements] = useState<Set<string>>(new Set())
  const observerRef = useRef<IntersectionObserver | null>(null)

  useEffect(() => {
    setIsVisible(true)

    observerRef.current = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const elementId = entry.target.getAttribute("data-scroll-id")
            if (elementId) {
              setScrollElements((prev) => new Set([...prev, elementId]))
            }
          }
        })
      },
      { threshold: 0.1, rootMargin: "50px" },
    )

    const scrollElements = document.querySelectorAll("[data-scroll-id]")
    scrollElements.forEach((el) => observerRef.current?.observe(el))

    return () => observerRef.current?.disconnect()
  }, [])

  const handleFileUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (file) {
      setIsAnalyzing(true)
      setUploadProgress(0)

      const interval = setInterval(() => {
        setUploadProgress((prev) => {
          if (prev >= 100) {
            clearInterval(interval)
            setTimeout(() => {
              setIsAnalyzing(false)
              setAnalysisComplete(true)
            }, 500)
            return 100
          }
          return prev + 10
        })
      }, 200)
    }
  }

  const features = [
    { icon: Eye, title: "ЧИСТОТА", description: "Анализ внешнего состояния" },
    { icon: Shield, title: "ПОВРЕЖДЕНИЯ", description: "Обнаружение дефектов" },
    { icon: Palette, title: "КРАСКА", description: "Оценка лакокрасочного покрытия" },
    { icon: Car, title: "СОСТОЯНИЕ КУЗОВА", description: "Комплексная диагностика" },
    { icon: Calendar, title: "ВОЗРАСТ", description: "Определение года выпуска" },
  ]

  const stats = [
    { number: "22", label: "КЛАССА", sublabel: "классификации" },
    { number: "89.2%", label: "ТОЧНОСТЬ", sublabel: "на тест-данных" },
    { number: "<1 СЕК", label: "АНАЛИЗ", sublabel: "время обработки" },
  ]

  return (
    <div className="min-h-screen bg-jolyn-dark text-jolyn-light">
      <header className="fixed top-0 w-full z-50 bg-jolyn-dark/90 backdrop-blur-sm border-b border-jolyn-accent/20">
        <div className="container mx-auto px-4 py-4 flex justify-between items-center">
          <div className="flex items-center space-x-2 minimal-glow">
            <div className="w-8 h-8 bg-jolyn-primary rounded-lg flex items-center justify-center">
              <Car className="w-5 h-5 text-white" />
            </div>
            <TypewriterText text="Jolyn Bolsyn" speed={150} className="text-xl font-bold text-jolyn-accent" />
          </div>
          <nav className="hidden md:flex space-x-8">
            <a href="#features" className="hover:text-jolyn-accent transition-colors duration-300">
              Возможности
            </a>
            <a href="#demo" className="hover:text-jolyn-accent transition-colors duration-300">
              Демо
            </a>
            <a href="#stats" className="hover:text-jolyn-accent transition-colors duration-300">
              Статистика
            </a>
            <a href="#contact" className="hover:text-jolyn-accent transition-colors duration-300">
              Контакты
            </a>
          </nav>
        </div>
      </header>

      <section className="pt-24 pb-16 px-4">
        <div className="container mx-auto text-center">
          <div className={`transition-all duration-1000 ${isVisible ? "animate-fade-in-up" : "opacity-0"}`}>
            <div className="mb-8">
              <InteractiveCar className="mx-auto mb-8" />
            </div>

            <h1 className="text-4xl md:text-6xl font-bold mb-6 text-balance">
              <TypewriterText text="РЕВОЛЮЦИЯ" speed={120} className="text-jolyn-accent block mb-2" />
              <TypewriterText text="В АНАЛИЗЕ АВТОМОБИЛЕЙ" speed={100} className="text-jolyn-primary block" />
            </h1>

            <div className="text-xl md:text-2xl mb-8 text-jolyn-light/80 text-pretty">
              <TypewriterText
                text="Искусственный интеллект для точной оценки состояния транспортных средств"
                speed={50}
              />
            </div>

            <div className="flex flex-col sm:flex-row gap-4 justify-center mb-12">
              <Button
                size="lg"
                className="bg-jolyn-primary hover:bg-jolyn-accent text-white font-semibold px-8 py-4 rounded-lg transition-all duration-300 hover:transform hover:-translate-y-1 minimal-glow"
              >
                <Cpu className="w-5 h-5 mr-2" />
                Попробовать бесплатно
              </Button>
              <Button
                variant="outline"
                size="lg"
                className="border-jolyn-accent text-jolyn-accent hover:bg-jolyn-accent hover:text-jolyn-primary font-semibold px-8 py-4 rounded-lg transition-all duration-300 bg-transparent minimal-glow"
              >
                <Play className="w-5 h-5 mr-2" />
                Смотреть демо
              </Button>
            </div>

            <div className="animate-bounce">
              <ArrowDown className="w-8 h-8 mx-auto text-jolyn-accent" />
            </div>
          </div>
        </div>
      </section>

      <section className="py-16 px-4 bg-gradient-to-b from-jolyn-dark to-black/50">
        <div className="container mx-auto text-center">
          <blockquote
            className={`text-2xl md:text-3xl font-light italic mb-12 text-jolyn-light/90 text-balance scroll-reveal ${scrollElements.has("problem-quote") ? "revealed" : ""}`}
            data-scroll-id="problem-quote"
          >
            <TypewriterText
              text="Традиционная оценка автомобилей занимает часы и часто субъективна. Мы решили эту проблему."
              speed={30}
            />
          </blockquote>

          <div className="grid md:grid-cols-3 gap-8">
            {[
              { icon: Clock, title: "Экономия времени", desc: "От часов до секунд" },
              { icon: Target, title: "Высокая точность", desc: "89.2% точность анализа" },
              { icon: Award, title: "Объективность", desc: "Исключение человеческого фактора" },
            ].map((item, index) => (
              <div
                key={index}
                className={`flex flex-col items-center minimal-card p-6 rounded-lg scroll-scale ${scrollElements.has(`problem-${index}`) ? "revealed" : ""}`}
                data-scroll-id={`problem-${index}`}
              >
                <item.icon className="w-12 h-12 text-jolyn-accent mb-4" />
                <h3 className="text-lg font-semibold mb-2">
                  <TypewriterText text={item.title} speed={80} />
                </h3>
                <p className="text-jolyn-light/70">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="py-16 px-4">
        <div className="container mx-auto">
          <div className="text-center mb-12">
            <h2
              className={`text-3xl md:text-4xl font-bold mb-8 text-jolyn-accent scroll-reveal ${scrollElements.has("solution-title") ? "revealed" : ""}`}
              data-scroll-id="solution-title"
            >
              <TypewriterText text="Как это работает" speed={100} />
            </h2>

            <div className="mb-8">
              <InteractiveCar isScanning={isAnalyzing} className="mx-auto" />
            </div>

            <div className="grid md:grid-cols-3 gap-8">
              {[
                {
                  icon: Upload,
                  title: "ЗАГРУЗИТЕ ФОТО",
                  time: "5 сек",
                  desc: "Просто перетащите изображение",
                },
                {
                  icon: Cpu,
                  title: "AI АНАЛИЗ",
                  time: "30 сек",
                  desc: "Нейросеть обрабатывает данные",
                },
                {
                  icon: CheckCircle,
                  title: "ПОЛУЧИТЕ РЕЗУЛЬТАТ",
                  time: "мгновенно",
                  desc: "Подробный отчет готов",
                },
              ].map((step, index) => (
                <div
                  key={index}
                  className={`flex flex-col items-center minimal-card p-6 rounded-lg scroll-slide-${index % 2 === 0 ? "left" : "right"} ${scrollElements.has(`solution-${index}`) ? "revealed" : ""}`}
                  data-scroll-id={`solution-${index}`}
                >
                  <div className="w-16 h-16 bg-jolyn-primary rounded-full flex items-center justify-center mb-4 minimal-glow">
                    <step.icon className="w-8 h-8 text-white" />
                  </div>
                  <h3 className="text-xl font-semibold mb-2">
                    <TypewriterText text={step.title} speed={60} />
                  </h3>
                  <p className="text-jolyn-light/70 mb-2">{step.time}</p>
                  <p className="text-sm text-jolyn-light/60">{step.desc}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section id="features" className="py-16 px-4 bg-gradient-to-b from-black/50 to-jolyn-dark">
        <div className="container mx-auto">
          <div className="text-center mb-12">
            <h2
              className={`text-3xl md:text-4xl font-bold mb-4 text-jolyn-accent scroll-reveal ${scrollElements.has("features-title") ? "revealed" : ""}`}
              data-scroll-id="features-title"
            >
              <TypewriterText text="Возможности анализа" speed={80} />
            </h2>
            <p
              className={`text-xl text-jolyn-light/80 scroll-reveal ${scrollElements.has("features-subtitle") ? "revealed" : ""}`}
              data-scroll-id="features-subtitle"
            >
              <TypewriterText text="5 параметров анализа с точностью 89.2%" speed={50} />
            </p>
          </div>

          <div className="grid md:grid-cols-3 lg:grid-cols-5 gap-6">
            {features.map((feature, index) => (
              <Card
                key={index}
                className={`minimal-card scroll-scale ${scrollElements.has(`feature-${index}`) ? "revealed" : ""}`}
                data-scroll-id={`feature-${index}`}
              >
                <CardContent className="p-6 text-center">
                  <feature.icon className="w-12 h-12 text-jolyn-accent mx-auto mb-4" />
                  <h3 className="font-bold text-jolyn-accent mb-2">
                    <TypewriterText text={feature.title} speed={60} />
                  </h3>
                  <p className="text-sm text-jolyn-light/70">{feature.description}</p>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      </section>

      <section id="demo" className="py-16 px-4">
        <div className="container mx-auto max-w-4xl">
          <div className="text-center mb-12">
            <h2
              className={`text-3xl md:text-4xl font-bold mb-4 text-jolyn-accent scroll-reveal ${scrollElements.has("demo-title") ? "revealed" : ""}`}
              data-scroll-id="demo-title"
            >
              <TypewriterText text="Попробуйте прямо сейчас" speed={80} />
            </h2>
            <p
              className={`text-xl text-jolyn-light/80 scroll-reveal ${scrollElements.has("demo-subtitle") ? "revealed" : ""}`}
              data-scroll-id="demo-subtitle"
            >
              <TypewriterText text="Загрузите фото автомобиля и получите анализ" speed={50} />
            </p>
          </div>

          <Card
            className={`minimal-card scroll-scale ${scrollElements.has("demo-card") ? "revealed" : ""}`}
            data-scroll-id="demo-card"
          >
            <CardContent className="p-8">
              <div className="border-2 border-dashed border-jolyn-accent/50 rounded-lg p-12 text-center hover:border-jolyn-accent hover:bg-jolyn-accent/5 transition-all duration-300">
                <input type="file" accept="image/*" onChange={handleFileUpload} className="hidden" id="file-upload" />
                <label htmlFor="file-upload" className="cursor-pointer">
                  <Upload className="w-16 h-16 text-jolyn-accent mx-auto mb-4" />
                  <h3 className="text-xl font-semibold mb-2 text-jolyn-accent">
                    <TypewriterText text="Перетащите изображение сюда" speed={60} />
                  </h3>
                  <p className="text-jolyn-light/70 mb-4">или нажмите для выбора файла</p>
                  <Badge variant="outline" className="border-jolyn-accent text-jolyn-accent minimal-glow">
                    JPG, PNG до 10MB
                  </Badge>
                </label>
              </div>

              {isAnalyzing && (
                <div className="mt-8 animate-slide-up">
                  <div className="flex items-center justify-between mb-2">
                    <TypewriterText text="Анализ изображения..." speed={80} className="text-jolyn-accent" />
                    <span className="text-jolyn-accent font-mono">{uploadProgress}%</span>
                  </div>
                  <div className="w-full bg-black/50 rounded-full h-2 overflow-hidden">
                    <div
                      className="bg-jolyn-accent h-2 rounded-full transition-all duration-300"
                      style={{ width: `${uploadProgress}%` }}
                    />
                  </div>
                </div>
              )}

              {analysisComplete && (
                <div className="mt-8 p-6 minimal-card rounded-lg animate-zoom-in-rotate">
                  <div className="flex items-center mb-4">
                    <CheckCircle className="w-6 h-6 text-jolyn-accent mr-2" />
                    <h4 className="text-lg font-semibold text-jolyn-accent">
                      <TypewriterText text="Анализ завершен" speed={80} />
                    </h4>
                  </div>
                  <div className="grid md:grid-cols-2 gap-4 text-sm">
                    {[
                      { label: "Чистота:", value: "Хорошая (8.2/10)" },
                      { label: "Повреждения:", value: "Минимальные" },
                      { label: "Краска:", value: "Оригинальная" },
                      { label: "Возраст:", value: "2019-2020" },
                    ].map((item, index) => (
                      <div key={index}>
                        <span className="text-jolyn-light/70">{item.label}</span>
                        <span className="ml-2 text-jolyn-accent font-semibold">{item.value}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </section>

      <section id="stats" className="py-16 px-4 bg-gradient-to-b from-jolyn-dark to-black/50">
        <div className="container mx-auto">
          <div className="grid md:grid-cols-3 gap-8 text-center">
            {stats.map((stat, index) => (
              <div
                key={index}
                className={`p-8 minimal-card rounded-lg scroll-scale ${scrollElements.has(`stat-${index}`) ? "revealed" : ""}`}
                data-scroll-id={`stat-${index}`}
              >
                <div className="text-4xl md:text-6xl font-bold text-jolyn-accent mb-2 font-mono">
                  <TypewriterText text={stat.number} speed={100} />
                </div>
                <div className="text-xl font-semibold text-jolyn-primary mb-1">
                  <TypewriterText text={stat.label} speed={80} />
                </div>
                <div className="text-jolyn-light/70">{stat.sublabel}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="py-16 px-4">
        <div className="container mx-auto text-center">
          <h2
            className={`text-3xl md:text-4xl font-bold mb-6 text-balance scroll-reveal ${scrollElements.has("cta-title") ? "revealed" : ""}`}
            data-scroll-id="cta-title"
          >
            <TypewriterText text="Готовы революционизировать оценку автомобилей?" speed={60} />
          </h2>
          <p
            className={`text-xl text-jolyn-light/80 mb-8 text-pretty scroll-reveal ${scrollElements.has("cta-subtitle") ? "revealed" : ""}`}
            data-scroll-id="cta-subtitle"
          >
            <TypewriterText text="Присоединяйтесь к будущему автомобильной диагностики уже сегодня" speed={40} />
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center">
            <Button
              size="lg"
              className={`bg-jolyn-primary hover:bg-jolyn-accent text-white font-semibold px-8 py-4 rounded-lg transition-all duration-300 hover:transform hover:-translate-y-1 minimal-glow scroll-scale ${scrollElements.has("cta-button-1") ? "revealed" : ""}`}
              data-scroll-id="cta-button-1"
            >
              <Cpu className="w-5 h-5 mr-2" />
              Начать использовать
            </Button>
            <Button
              variant="outline"
              size="lg"
              className={`border-jolyn-accent text-jolyn-accent hover:bg-jolyn-accent hover:text-jolyn-primary font-semibold px-8 py-4 rounded-lg transition-all duration-300 bg-transparent minimal-glow scroll-scale ${scrollElements.has("cta-button-2") ? "revealed" : ""}`}
              data-scroll-id="cta-button-2"
            >
              <Settings className="w-5 h-5 mr-2" />
              Связаться с нами
            </Button>
          </div>
        </div>
      </section>

      <footer className="py-8 px-4 border-t border-jolyn-accent/20">
        <div className="container mx-auto text-center">
          <div className="flex items-center justify-center space-x-2 mb-4 minimal-glow">
            <div className="w-6 h-6 bg-jolyn-primary rounded flex items-center justify-center">
              <Car className="w-4 h-4 text-white" />
            </div>
            <TypewriterText text="Jolyn Bolsyn" speed={120} className="text-lg font-bold text-jolyn-accent" />
          </div>
          <p className="text-jolyn-light/60">
            <TypewriterText
              text="© 2024 Jolyn Bolsyn. AI-система анализа состояния автомобилей для inDrive."
              speed={30}
            />
          </p>
        </div>
      </footer>
    </div>
  )
}
