/**
 * PostCSS pipeline: tailwindcss + autoprefixer.
 *
 * postcss.config.mjs (not .js) because Next.js 15 prefers ESM configs.
 * The config is loaded once at build time; runtime cost is zero.
 */
export default {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
  },
};
