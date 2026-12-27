import { memo, useEffect, useId, useState } from "react";
import { motion } from "motion/react";

const DRAW_MS = 450;
const EASE_IN_OUT = [0.77, 0, 0.175, 1];

/** One pass link. Traces in on mount; if its weight changes it morphs in place. */
export const Edge = memo(function Edge({ geo, color, opacity, delay, dim, reduce }) {
  const maskId = useId();
  // The delay belongs to this edge's entrance, so later renders can't restart it.
  const [enterDelay] = useState(delay);
  const [drawn, setDrawn] = useState(reduce);

  useEffect(() => {
    if (drawn) return;
    const id = setTimeout(() => setDrawn(true), enterDelay + DRAW_MS + 40);
    return () => clearTimeout(id);
  }, [drawn, enterDelay]);

  return (
    <motion.g
      initial={{ opacity: reduce ? 0 : 1 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0, transition: { duration: 0.12 } }}
      transition={{ duration: 0.2 }}
    >
      {!drawn && (
        // Dropped once drawn, so a settled pitch has no masks left to repaint.
        <mask id={maskId} maskUnits="userSpaceOnUse" x="-10" y="-10" width="140" height="140">
          <path className="edge-trace" d={geo.trace} pathLength="1" style={{ animationDelay: `${enterDelay}ms` }} />
        </mask>
      )}
      <g className={dim ? "edge is-dim" : "edge"} mask={drawn ? undefined : `url(#${maskId})`}>
        <motion.path
          initial={false}
          animate={{ d: geo.d, fill: color, fillOpacity: opacity }}
          transition={{ duration: reduce ? 0 : 0.3, ease: EASE_IN_OUT }}
        />
      </g>
    </motion.g>
  );
});
