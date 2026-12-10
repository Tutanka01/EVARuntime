import type {
  InputHTMLAttributes,
  ReactNode,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from "react";

export const INPUT_BASE =
  "w-full h-8 px-2.5 text-xs rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-primary)] placeholder:text-[var(--text-faint)] transition-colors hover:border-[var(--text-muted)] focus:border-[var(--border-focus)] focus:outline-none disabled:opacity-50 disabled:cursor-not-allowed";

interface FieldProps {
  label: string;
  hint?: string;
  required?: boolean;
  htmlFor?: string;
  children: ReactNode;
  className?: string;
}

export function Field({
  label,
  hint,
  required,
  htmlFor,
  children,
  className = "",
}: FieldProps) {
  return (
    <div className={className}>
      <label
        htmlFor={htmlFor}
        className="block text-[11px] font-medium text-[var(--text-secondary)] mb-1"
      >
        {label}
        {required && <span className="text-[var(--signal-danger-text)] ml-0.5">*</span>}
      </label>
      {children}
      {hint && (
        <p className="text-[11px] text-[var(--text-muted)] mt-1 leading-snug">
          {hint}
        </p>
      )}
    </div>
  );
}

export function Input({
  className = "",
  mono = false,
  ...rest
}: InputHTMLAttributes<HTMLInputElement> & { mono?: boolean }) {
  return (
    <input
      className={`${INPUT_BASE} ${mono ? "font-mono" : ""} ${className}`}
      {...rest}
    />
  );
}

export function Select({
  className = "",
  mono = false,
  ...rest
}: SelectHTMLAttributes<HTMLSelectElement> & { mono?: boolean }) {
  return (
    <select
      className={`${INPUT_BASE} ${mono ? "font-mono" : ""} ${className}`}
      {...rest}
    />
  );
}

export function Textarea({
  className = "",
  mono = false,
  ...rest
}: TextareaHTMLAttributes<HTMLTextAreaElement> & { mono?: boolean }) {
  return (
    <textarea
      className={`w-full px-2.5 py-2 text-xs rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-primary)] placeholder:text-[var(--text-faint)] transition-colors hover:border-[var(--text-muted)] focus:border-[var(--border-focus)] focus:outline-none disabled:opacity-50 ${
        mono ? "font-mono" : ""
      } ${className}`}
      {...rest}
    />
  );
}
