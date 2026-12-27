import { useSyncExternalStore } from "react";

export function useMedia(query) {
  return useSyncExternalStore(
    (cb) => {
      const m = window.matchMedia(query);
      m.addEventListener("change", cb);
      return () => m.removeEventListener("change", cb);
    },
    () => window.matchMedia(query).matches,
  );
}
export const useReduced = () => useMedia("(prefers-reduced-motion: reduce)");
export const useVertical = () => useMedia("(max-width: 700px)");
