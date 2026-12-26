export function FrontierChart({ svg }: { svg: string }) {
  return (
    <div
      role="region"
      aria-label="Chart of cost against pass rate, scrollable"
      tabIndex={0}
      className="mt-6 overflow-x-auto"
    >
      <div
        role="img"
        aria-label="Cost per question against pass rate for each strategy. The table below lists the main points."
        className="min-w-[640px] [&>svg]:block [&>svg]:h-auto [&>svg]:w-full"
        dangerouslySetInnerHTML={{ __html: svg }}
      />
    </div>
  );
}
