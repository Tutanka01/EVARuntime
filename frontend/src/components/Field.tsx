import { useEffect, useState } from "react";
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

/**
 * Champ entier : garde le texte saisi tel quel pendant la frappe (un champ vidé
 * ne retombe pas sur une valeur par défaut qui se concatène à la suite) et ne
 * transmet que des entiers valides ; à la sortie du champ, le texte invalide
 * revient à la dernière valeur retenue.
 */
export function IntInput({
  value,
  onValue,
  className = "",
  mono = false,
  ...rest
}: Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "type"> & {
  value: number;
  onValue: (n: number) => void;
  mono?: boolean;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => {
    setText((prev) => (Number.parseInt(prev, 10) === value ? prev : String(value)));
  }, [value]);
  return (
    <input
      {...rest}
      type="number"
      inputMode="numeric"
      value={text}
      className={`${INPUT_BASE} ${mono ? "font-mono" : ""} ${className}`}
      onChange={(e) => {
        setText(e.target.value);
        const n = Number.parseInt(e.target.value, 10);
        if (Number.isFinite(n)) onValue(n);
      }}
      onBlur={(e) => {
        if (!Number.isFinite(Number.parseInt(text, 10))) setText(String(value));
        rest.onBlur?.(e);
      }}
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
