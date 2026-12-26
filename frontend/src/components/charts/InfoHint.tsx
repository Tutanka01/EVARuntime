import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Info } from "lucide-react";

interface InfoHintProps {
  /** Définition : ce que mesure la valeur et comment elle est calculée. */
  children: ReactNode;
  /** Sujet, lu par les lecteurs d'écran : « Définition : premier token ». */
  label: string;
  /** Mot souligné servant de déclencheur, à la place de l'icône. */
  trigger?: ReactNode;
}

const MARGIN = 8;

/**
 * Définition à la demande : survol, focus clavier ou toucher. Posée sur `body`
 * pour n'être coupée par aucune carte ; Échap la ferme sans fermer ce qui l'entoure.
 */
export function InfoHint({ children, label, trigger }: InfoHintProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const button = useRef<HTMLButtonElement | null>(null);
  const bubble = useRef<HTMLDivElement | null>(null);
  // Un toucher donne le focus puis clique : sans cela, il ouvrirait et refermerait.
  const openedAt = useRef(0);

  const show = () => {
    setOpen((was) => {
      if (!was) openedAt.current = Date.now();
      return true;
    });
  };

  useLayoutEffect(() => {
    const anchor = button.current;
    const el = bubble.current;
    if (!open || !anchor || !el) return;
    const place = () => {
      const a = anchor.getBoundingClientRect();
      const { offsetWidth: w, offsetHeight: h } = el;
      const left = Math.max(MARGIN, Math.min(a.left + a.width / 2 - w / 2, window.innerWidth - w - MARGIN));
      const above = a.top - h - 6;
      const top = a.bottom + 6 + h > window.innerHeight - MARGIN && above > MARGIN ? above : a.bottom + 6;
      el.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
    };
    place();
    window.addEventListener("scroll", place, true);
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopImmediatePropagation();
      setOpen(false);
    };
    const onDown = (e: PointerEvent) => {
      if (!button.current?.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("keydown", onKey, true);
    document.addEventListener("pointerdown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      document.removeEventListener("pointerdown", onDown);
    };
  }, [open]);

  return (
    <>
      <button
        ref={button}
        type="button"
        aria-label={trigger ? undefined : `Définition : ${label}`}
        aria-expanded={open}
        aria-describedby={open ? id : undefined}
        onPointerEnter={(e) => e.pointerType === "mouse" && show()}
        onPointerLeave={(e) => e.pointerType === "mouse" && document.activeElement !== e.currentTarget && setOpen(false)}
        onFocus={show}
        onBlur={() => setOpen(false)}
        onClick={() => (open && Date.now() - openedAt.current > 350 ? setOpen(false) : show())}
        className={
          trigger
            ? "relative z-10 cursor-help rounded-sm text-left underline decoration-[var(--text-faint)] decoration-dotted underline-offset-[3px] hover:decoration-[var(--text-secondary)]"
            : // Zone tactile de 28 px autour d'une icône discrète.
              "relative z-10 -m-1.5 inline-flex h-7 w-7 shrink-0 cursor-help items-center justify-center rounded-md align-middle text-[var(--text-muted)] hover:text-[var(--text-primary)]"
        }
      >
        {trigger ?? <Info className="h-3.5 w-3.5" aria-hidden="true" />}
      </button>
      {open &&
        createPortal(
          <div
            ref={bubble}
            id={id}
            role="tooltip"
            className="eva-popover eva-shadow-float pointer-events-none fixed left-0 top-0 z-[60] w-max max-w-[min(20rem,calc(100vw-1rem))] rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-3 py-2 text-[11px] leading-relaxed font-normal text-[var(--text-secondary)]"
          >
            {children}
          </div>,
          document.body
        )}
    </>
  );
}
