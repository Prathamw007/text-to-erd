import { useEffect, useRef } from "react";

const TURNSTILE_SCRIPT_ID = "cf-turnstile-script";
const TURNSTILE_SCRIPT_SRC =
  "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";

let scriptPromise = null;

function loadTurnstileScript() {
  if (typeof window === "undefined") {
    return Promise.reject(new Error("Turnstile requires a browser environment."));
  }
  if (window.turnstile) {
    return Promise.resolve(window.turnstile);
  }
  if (scriptPromise) {
    return scriptPromise;
  }

  scriptPromise = new Promise((resolve, reject) => {
    const existing = document.getElementById(TURNSTILE_SCRIPT_ID);
    if (existing) {
      existing.addEventListener("load", () => resolve(window.turnstile));
      existing.addEventListener("error", () =>
        reject(new Error("Failed to load Cloudflare Turnstile script."))
      );
      return;
    }

    const script = document.createElement("script");
    script.id = TURNSTILE_SCRIPT_ID;
    script.src = TURNSTILE_SCRIPT_SRC;
    script.async = true;
    script.defer = true;
    script.onload = () => {
      if (window.turnstile) {
        resolve(window.turnstile);
      } else {
        reject(new Error("Cloudflare Turnstile API did not initialize."));
      }
    };
    script.onerror = () => {
      scriptPromise = null;
      reject(new Error("Failed to load Cloudflare Turnstile verification."));
    };
    document.head.appendChild(script);
  });

  return scriptPromise;
}

/**
 * Cloudflare Turnstile widget (Managed / interaction-only appearance).
 * Uses ONLY the public VITE_TURNSTILE_SITE_KEY — never any secret key.
 */
export default function TurnstileWidget({
  siteKey,
  resetKey = 0,
  onToken,
  onExpire,
  onError,
}) {
  const containerRef = useRef(null);
  const widgetIdRef = useRef(null);
  const callbacksRef = useRef({ onToken, onExpire, onError });
  callbacksRef.current = { onToken, onExpire, onError };

  useEffect(() => {
    if (!siteKey || !containerRef.current) return undefined;

    let cancelled = false;

    loadTurnstileScript()
      .then((turnstile) => {
        if (cancelled || !containerRef.current) return;
        widgetIdRef.current = turnstile.render(containerRef.current, {
          sitekey: siteKey,
          theme: "light",
          appearance: "interaction-only",
          callback: (token) => callbacksRef.current.onToken?.(token),
          "expired-callback": () => {
            callbacksRef.current.onToken?.("");
            callbacksRef.current.onExpire?.();
          },
          "error-callback": () => {
            callbacksRef.current.onToken?.("");
            callbacksRef.current.onError?.(
              "Verification check failed to load. Please refresh or disable blockers for this page."
            );
          },
        });
      })
      .catch((err) => {
        if (!cancelled) {
          callbacksRef.current.onError?.(
            err?.message || "Unable to initialize verification check."
          );
        }
      });

    return () => {
      cancelled = true;
      if (widgetIdRef.current !== null && window.turnstile) {
        try {
          window.turnstile.remove(widgetIdRef.current);
        } catch {
          // Ignore cleanup errors during unmount
        }
        widgetIdRef.current = null;
      }
    };
  }, [siteKey]);

  useEffect(() => {
    if (resetKey === 0) return;
    if (widgetIdRef.current !== null && window.turnstile) {
      try {
        window.turnstile.reset(widgetIdRef.current);
      } catch {
        // Ignore reset errors if widget is mid-teardown
      }
    }
  }, [resetKey]);

  if (!siteKey) return null;

  return (
    <div
      ref={containerRef}
      className="cf-turnstile-slot min-h-[1px]"
      aria-label="Human verification"
    />
  );
}
