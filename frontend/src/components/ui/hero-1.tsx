"use client"

import { ChevronRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import React from "react"

interface HeroProps {
  eyebrow?: string
  title: React.ReactNode
  subtitle: React.ReactNode
  ctaLabel?: string
  ctaHref?: string
  onCtaClick?: () => void
}

export function Hero({
  eyebrow = "Innovate Without Limits",
  title,
  subtitle,
  ctaLabel = "Explore Now",
  ctaHref = "#",
  onCtaClick
}: HeroProps) {
  return (
    <section
      id="hero"
      className="relative mx-auto w-full pt-16 pb-72 px-6 text-center md:px-8 
      min-h-[calc(100vh-60px)] flex flex-col justify-center items-center
      bg-[linear-gradient(to_bottom,#000_0%,#000_50%,transparent_100%)]"
    >
      {/* Grid BG */}
      <div
        className="absolute -z-10 inset-0 opacity-40 h-[600px] w-full 
        bg-[linear-gradient(to_right,#555_1px,transparent_1px),linear-gradient(to_bottom,#555_1px,transparent_1px)] 
        bg-[size:6rem_5rem] 
        [mask-image:radial-gradient(ellipse_80%_50%_at_50%_0%,#000_70%,transparent_110%)]"
      />

      {/* Radial Accent (Moon) */}
      <div
        className="absolute left-1/2 top-[calc(100%-80px)] lg:top-[calc(100%-120px)] 
        h-[500px] w-[700px] md:h-[500px] md:w-[1100px] lg:h-[750px] lg:w-[140%] 
        -translate-x-1/2 rounded-[100%] border-white/20 bg-black 
        bg-[radial-gradient(closest-side,#000_82%,#ffffff)] 
        animate-fade-up pointer-events-none"
        style={{
          maskImage: 'linear-gradient(to bottom, black 0%, black 120px, transparent 250px)',
          WebkitMaskImage: 'linear-gradient(to bottom, black 0%, black 120px, transparent 250px)'
        }}
      />
      {/* Eyebrow */}
      {eyebrow && (
        <div className="group w-full max-w-[85vw] md:max-w-fit cursor-default mb-6 relative z-10">
          <span
            className="text-xs md:text-sm text-gray-300 font-geist px-4 py-2 
            bg-gradient-to-tr from-zinc-300/5 via-gray-400/5 to-transparent  
            border-[2px] border-white/10 
            rounded-3xl w-full tracking-tight uppercase flex items-center justify-center flex-wrap gap-2 text-center"
          >
            {eyebrow}
            <ChevronRight className="inline w-4 h-4 ml-2 transition-transform duration-300 group-hover:translate-x-1 shrink-0" />
          </span>
        </div>
      )}

      {/* Title */}
      <h1
        className="relative z-10 animate-fade-in -translate-y-4 text-balance 
        bg-gradient-to-br from-white from-30% to-white/40 
        bg-clip-text py-6 text-5xl font-semibold leading-none tracking-tighter 
        text-transparent opacity-0 sm:text-6xl md:text-7xl lg:text-8xl"
      >
        {title}
      </h1>

      {/* Subtitle */}
      <p
        className="relative z-10 animate-fade-in mb-12 -translate-y-4 text-balance 
        text-lg tracking-tight text-gray-400 
        opacity-0 md:text-xl max-w-3xl"
      >
        {subtitle}
      </p>

      {/* CTA */}
      {ctaLabel && (
        <div className="flex justify-center mt-8 relative z-20">
          {/* Dark backdrop so button is always readable over the moon glow */}
          <div className="absolute inset-0 -inset-x-16 rounded-full blur-2xl bg-black/60 -z-10" />
          <Button
            asChild={!onCtaClick}
            onClick={onCtaClick}
            className="w-fit md:w-52 z-20 font-geist tracking-tighter text-center text-lg cursor-pointer bg-white text-black hover:bg-white/90 rounded-md h-12"
          >
            {onCtaClick ? (
              <span>{ctaLabel}</span>
            ) : (
              <a href={ctaHref}>{ctaLabel}</a>
            )}
          </Button>
        </div>
      )}

      {/* Bottom Fade */}
      <div
        className="animate-fade-up relative mt-24 opacity-0 [perspective:2000px] 
        after:absolute after:inset-0 after:z-50 
        after:[background:linear-gradient(to_top,hsl(var(--background))_10%,transparent)]"
      />
    </section>
  )
}
