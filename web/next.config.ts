import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // The invented experiment pages are gone; keep old links working.
  redirects: async () =>
    ["/experiments", "/experiments/:path*", "/runs/:path*"].map((source) => ({
      source,
      destination: "/numbers",
      permanent: false,
    })),
};

export default nextConfig;
