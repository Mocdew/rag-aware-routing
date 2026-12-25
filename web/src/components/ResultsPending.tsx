export function ResultsPending() {
  return (
    <div className="mt-6 max-w-3xl rounded-lg bg-wash p-5 text-[15px] leading-relaxed text-muted">
      <p className="font-semibold text-ink">No results yet</p>
      <p className="mt-1.5">
        The benchmark hasn&apos;t been run in full. Pass rates and costs for every router
        will appear here once it has.
      </p>
    </div>
  );
}
