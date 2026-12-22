"use client";

import { useEffect, useRef, useState } from "react";

/* Adapted from 21st.dev @shadcnspace/number-ticker-01 (id 21511) */

type NumberTickerProps = {
  end: number;
  start?: number;
  duration?: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  className?: string;
};

function NumberTicker({
  end,
  start = 0,
  duration = 1.6,
  decimals = 0,
  prefix = "",
  suffix = "",
  className,
}: NumberTickerProps) {
  const reduced =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const [value, setValue] = useState(reduced ? end : start);
  const startTimeRef = useRef<number | null>(null);

  useEffect(() => {
    if (reduced) {
      setValue(end);
      return;
    }
    startTimeRef.current = null;
    let frame: number;

    const animate = (timestamp: number) => {
      if (!startTimeRef.current) startTimeRef.current = timestamp;
      const progress = timestamp - startTimeRef.current;
      const percent = Math.min(progress / (duration * 1000), 1);
      const eased = 1 - Math.pow(1 - percent, 3);
      setValue(start + (end - start) * eased);

      if (percent < 1) {
        frame = requestAnimationFrame(animate);
      }
    };

    frame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frame);
  }, [start, end, duration, reduced]);

  const formatted =
    decimals > 0
      ? value.toFixed(decimals)
      : Math.round(value).toLocaleString("en-US");

  return (
    <span className={className}>
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
}

export default NumberTicker;
