import { useMemo } from 'react';

interface Token {
  kind: 'key' | 'string' | 'number' | 'bool' | 'null' | 'punct';
  text: string;
}

const TOKEN_RE =
  /("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)/g;

function tokenizeJson(raw: string): Token[] {
  const out: Token[] = [];
  let lastIndex = 0;
  TOKEN_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = TOKEN_RE.exec(raw)) !== null) {
    if (m.index > lastIndex) {
      out.push({ kind: 'punct', text: raw.slice(lastIndex, m.index) });
    }
    const val = m[0];
    if (val.startsWith('"')) {
      if (m[2]) {
        const colonIdx = val.lastIndexOf(':');
        out.push({ kind: 'key', text: val.slice(0, colonIdx) });
        out.push({ kind: 'punct', text: val.slice(colonIdx) });
      } else {
        out.push({ kind: 'string', text: val });
      }
    } else if (val === 'true' || val === 'false') {
      out.push({ kind: 'bool', text: val });
    } else if (val === 'null') {
      out.push({ kind: 'null', text: val });
    } else {
      out.push({ kind: 'number', text: val });
    }
    lastIndex = m.index + val.length;
  }
  if (lastIndex < raw.length) {
    out.push({ kind: 'punct', text: raw.slice(lastIndex) });
  }
  return out;
}

const TOKEN_CLASSES: Record<Token['kind'], string> = {
  key: 'text-teal-700 dark:text-teal-400',
  string: 'text-amber-700 dark:text-amber-300',
  number: 'text-emerald-700 dark:text-emerald-400',
  bool: 'text-purple-700 dark:text-purple-400',
  null: 'text-zinc-400 dark:text-zinc-500',
  punct: 'text-zinc-500 dark:text-zinc-500',
};

export function JsonHighlight({
  value,
  maxHeightClass = 'max-h-[520px]',
}: {
  value: unknown;
  maxHeightClass?: string;
}) {
  const formatted = useMemo(() => {
    try {
      return typeof value === 'string' ? value : JSON.stringify(value, null, 2);
    } catch {
      return String(value);
    }
  }, [value]);

  const tokens = useMemo(() => {
    // Cap syntax highlighting on huge payloads (>120 KB) for instant 60fps rendering
    if (formatted.length > 120_000) return null;
    return tokenizeJson(formatted);
  }, [formatted]);

  return (
    <pre
      className={`${maxHeightClass} font-mono-num overflow-auto rounded-md border border-zinc-200 bg-zinc-50 p-3 text-[11.5px] leading-[1.55] text-zinc-800 dark:border-zinc-800 dark:bg-[#0d0d10] dark:text-zinc-200`}
    >
      {tokens
        ? tokens.map((t, i) => (
            <span key={i} className={TOKEN_CLASSES[t.kind]}>
              {t.text}
            </span>
          ))
        : formatted}
    </pre>
  );
}
