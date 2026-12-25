import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import "./globals.css";
import { SiteHeader } from "@/components/SiteHeader";
import { SampleDataNotice } from "@/components/SampleDataNotice";
import { SiteFooter } from "@/components/SiteFooter";

export const metadata: Metadata = {
  title: "RagRoute — Cost-Aware LLM Routing for RAG",
  description:
    "An open benchmark and retrieve-first gateway testing whether retrieval signals let a router pick the cheapest model that still answers faithfully.",
};

const THEME_INIT_SCRIPT = `
(function() {
  try {
    var saved = localStorage.getItem('ragroute-theme');
    var theme = (saved === 'light' || saved === 'dark') ? saved : 'dark';
    document.documentElement.setAttribute('data-theme', theme);
  } catch (e) {
    document.documentElement.setAttribute('data-theme', 'dark');
  }
})();
`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      data-theme="dark"
      suppressHydrationWarning
      className={`${GeistSans.variable} ${GeistMono.variable}`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-dvh bg-paper font-sans text-ink antialiased">
        <div className="mx-auto max-w-5xl px-5 pb-24 sm:px-8">
          <SiteHeader />
          <SampleDataNotice />
          <main>{children}</main>
          <SiteFooter />
        </div>
      </body>
    </html>
  );
}
