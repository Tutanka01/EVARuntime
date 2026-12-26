import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type HTMLAttributes,
  type KeyboardEvent,
  type PointerEvent,
} from "react";

// ── Curseur partagé entre les graphes d'un même groupe ────────────────────────

type Listener = (at: number | null, source: symbol) => void;
const groups = new Map<string, Set<Listener>>();

function join(group: string, listener: Listener): () => void {
  const members = groups.get(group) ?? new Set();
  groups.set(group, members);
  members.add(listener);
  return () => {
    members.delete(listener);
    if (members.size === 0) groups.delete(group);
  };
}

export interface Cursor {
  /** Position lue ; null au repos. */
  index: number | null;
  /** Lu ici (infobulle) plutôt que dans un graphe voisin (réticule seul). */
  own: boolean;
  /** Ordonnée du pointeur ; null au clavier. */
  pointerY: number | null;
}

interface CursorOptions {
  count: number;
  /** Position du pointeur (px dans l'élément) → indice, ou null hors tracé. */
  indexAt: (x: number, y: number) => number | null;
  /** Synchronisation : indice ↔ abscisse commune (epoch ms). */
  group?: string;
  toShared?: (index: number) => number;
  fromShared?: (at: number) => number | null;
  onSelect?: (index: number) => void;
}

const IDLE: Cursor = { index: null, own: false, pointerY: null };

/**
 * Lecture d'un graphe à la souris, au doigt et au clavier (flèches, Origine,
 * Fin, Échap). Le tracé se comporte comme un curseur ARIA : un lecteur d'écran
 * annonce `valueText` à chaque pas.
 */
export function useCursor({ count, indexAt, group, toShared, fromShared, onSelect }: CursorOptions) {
  const [cursor, setCursor] = useState<Cursor>(IDLE);
  const id = useRef(Symbol("chart"));
  const latest = useRef({ fromShared, toShared, count });
  latest.current = { fromShared, toShared, count };
  const root = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!group) return;
    return join(group, (at, source) => {
      if (source === id.current) return;
      const index = at === null ? null : (latest.current.fromShared?.(at) ?? null);
      setCursor((c) => (c.index === index && !c.own ? c : { index, own: false, pointerY: null }));
    });
  }, [group]);

  const move = useCallback(
    (index: number | null, pointerY: number | null = null) => {
      setCursor(index === null ? IDLE : { index, own: true, pointerY });
      const at = index === null ? null : (latest.current.toShared?.(index) ?? null);
      if (group) groups.get(group)?.forEach((notify) => notify(at, id.current));
    },
    [group]
  );

  // Au doigt, la lecture reste affichée après le geste ; toucher ailleurs la ferme.
  useEffect(() => {
    if (!cursor.own) return;
    const close = (e: globalThis.PointerEvent) => {
      if (e.pointerType !== "mouse" && !root.current?.contains(e.target as Node)) move(null);
    };
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, [cursor.own, move]);

  const onPointer = (e: PointerEvent<HTMLElement>) => {
    root.current = e.currentTarget;
    const box = e.currentTarget.getBoundingClientRect();
    const y = e.clientY - box.top;
    const index = indexAt(e.clientX - box.left, y);
    if (index === null ? cursor.own : index !== cursor.index || !cursor.own || Math.abs((cursor.pointerY ?? -99) - y) > 3) {
      move(index, y);
    }
  };

  const onKeyDown = (e: KeyboardEvent<HTMLElement>) => {
    if (count === 0) return;
    const at = cursor.index;
    const page = Math.max(2, Math.round(count / 10));
    const next: Record<string, number> = {
      ArrowRight: at === null ? count - 1 : at + 1,
      ArrowUp: at === null ? count - 1 : at + 1,
      ArrowLeft: at === null ? count - 1 : at - 1,
      ArrowDown: at === null ? count - 1 : at - 1,
      PageUp: (at ?? count - 1) + page,
      PageDown: (at ?? count - 1) - page,
      Home: 0,
      End: count - 1,
    };
    const target = next[e.key];
    if (target !== undefined) {
      e.preventDefault();
      root.current = e.currentTarget;
      move(Math.min(count - 1, Math.max(0, target)));
    } else if (e.key === "Escape" && cursor.own) {
      // Ferme la lecture, pas la fenêtre qui contiendrait le graphe.
      e.preventDefault();
      e.stopPropagation();
      e.nativeEvent.stopImmediatePropagation();
      move(null);
    } else if (e.key === "Enter" && at !== null && onSelect) {
      e.preventDefault();
      onSelect(at);
    }
  };

  // Un sondage peut raccourcir la série sous le curseur.
  const index = cursor.index !== null && cursor.index < count ? cursor.index : null;

  const props: HTMLAttributes<HTMLDivElement> = {
    tabIndex: 0,
    role: "slider",
    "aria-valuemin": 0,
    "aria-valuemax": Math.max(0, count - 1),
    "aria-valuenow": index ?? Math.max(0, count - 1),
    onPointerMove: onPointer,
    onPointerDown: onPointer,
    onPointerLeave: (e) => {
      if (e.pointerType === "mouse") move(null);
    },
    onKeyDown,
    onBlur: () => move(null),
    onClick: onSelect && index !== null ? () => onSelect(index) : undefined,
  };
  return { cursor: { ...cursor, index }, props };
}
