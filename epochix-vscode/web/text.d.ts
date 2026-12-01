// Logs are compiled into the try-it bundle as text (esbuild.try.mjs), so the
// page needs no request to show a demo.
declare module "*.log" {
  const text: string;
  export default text;
}
