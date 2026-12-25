"use client";

import React, { useState } from "react";

export function CopyCitationButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2200);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      className="rounded-lg border border-line px-3 py-1.5 font-mono text-[12px] text-muted transition-colors hover:bg-wash hover:text-ink cursor-pointer"
    >
      <span aria-live="polite">{copied ? "Copied" : "Copy citation"}</span>
    </button>
  );
}
