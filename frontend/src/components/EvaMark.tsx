/**
 * Crisp geometric EVARuntime emblem inspired by the pixel-block wordmark
 * in docs/assets/evaruntime-logo.svg — monochrome high-contrast, zero glow.
 */
export function EvaMark({ className = "w-6 h-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect
        x="1"
        y="1"
        width="22"
        height="22"
        rx="5"
        className="fill-[var(--btn-primary-bg)]"
      />
      <path
        d="M7 6.5H17V9H10V10.75H15.25V13.25H10V15H17V17.5H7V6.5Z"
        className="fill-[var(--btn-primary-text)]"
      />
    </svg>
  );
}
