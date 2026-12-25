"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

const NAV_ITEMS = [
  { href: "/experiments", label: "Experiments", mobileHidden: false },
  { href: "/numbers", label: "Numbers", mobileHidden: true },
  { href: "/method", label: "Method", mobileHidden: false },
  { href: "/playground", label: "Playground", mobileHidden: false },
];

export function SiteHeader() {
  const pathname = usePathname();
  const [theme, setTheme] = useState<"dark" | "light">("dark");

  useEffect(() => {
    const current = document.documentElement.getAttribute("data-theme");
    if (current === "light" || current === "dark") {
      setTheme(current);
    }
  }, []);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("ragroute-theme", next);
    } catch {
      // ignore storage errors
    }
  };

  return (
    <header className="flex items-center justify-between py-6">
      <Link
        href="/"
        className="flex items-center gap-2.5 text-[18px] font-semibold tracking-tight text-ink"
      >
        <span
          aria-hidden="true"
          className="grid size-5 place-items-center rounded-[5px] bg-ink text-paper"
        >
          <svg
            viewBox="0 0 16 16"
            className="size-3.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M3 8h4l3-4h3" />
            <path d="M7 8l3 4h3" />
          </svg>
        </span>
        <span>RagRoute</span>
      </Link>

      <nav className="flex items-center gap-4 sm:gap-5 text-[15px] text-muted">
        {NAV_ITEMS.map((item) => {
          const active =
            pathname === item.href || pathname.startsWith(`${item.href}/`);
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`${item.mobileHidden ? "hidden sm:inline" : ""} transition-colors hover:text-ink ${
                active ? "text-ink font-medium" : "text-muted"
              }`}
            >
              {item.label}
            </Link>
          );
        })}

        <button
          type="button"
          onClick={toggleTheme}
          aria-label={
            theme === "dark" ? "Switch to light theme" : "Switch to dark theme"
          }
          title={
            theme === "dark" ? "Switch to light theme" : "Switch to dark theme"
          }
          className="grid size-9 place-items-center rounded-full text-muted transition-colors hover:bg-wash hover:text-ink cursor-pointer"
        >
          {/* Sun shown in dark mode */}
          <svg
            viewBox="0 0 24 24"
            className="hidden size-[18px] dark:block"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2.2M12 19.8V22M4.93 4.93l1.55 1.55M17.52 17.52l1.55 1.55M2 12h2.2M19.8 12H22M4.93 19.07l1.55-1.55M17.52 6.48l1.55-1.55" />
          </svg>
          {/* Moon shown in light mode */}
          <svg
            viewBox="0 0 24 24"
            className="block size-[18px] dark:hidden"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79Z" />
          </svg>
        </button>
      </nav>
    </header>
  );
}
