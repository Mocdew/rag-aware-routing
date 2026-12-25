import Link from "next/link";

export function SiteFooter() {
  return (
    <footer className="mt-20 flex flex-wrap justify-between gap-4 border-t border-line py-8 text-[14px] text-muted">
      <p>
        RagRoute — Cost-Aware LLM Routing for RAG.{" "}
        <Link href="/method" className="underline underline-offset-4 hover:text-ink">
          Method
        </Link>
        {", "}
        <Link href="/numbers" className="underline underline-offset-4 hover:text-ink">
          raw numbers
        </Link>
        {", and "}
        <Link
          href="/playground"
          className="underline underline-offset-4 hover:text-ink"
        >
          live gateway playground
        </Link>
        .
      </p>
      <p className="text-faint">
        MIT licence. LiteLLM + Groq · FAISS + BGE-small (TF-IDF on this demo).
      </p>
    </footer>
  );
}
