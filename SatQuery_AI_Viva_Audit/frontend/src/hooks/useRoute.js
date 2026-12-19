import { useState, useEffect } from 'react';

// A simple zero-dependency router that relies on window.history and popstate
export default function useRoute() {
  const [path, setPath] = useState(window.location.pathname);

  useEffect(() => {
    const handlePopState = () => {
      setPath(window.location.pathname);
    };

    // Standard browser back/forward buttons
    window.addEventListener('popstate', handlePopState);

    // Custom event to handle pushState from code
    window.addEventListener('pushstate', handlePopState);

    return () => {
      window.removeEventListener('popstate', handlePopState);
      window.removeEventListener('pushstate', handlePopState);
    };
  }, []);

  const navigate = (newPath) => {
    if (newPath === window.location.pathname) return;
    window.history.pushState({}, '', newPath);
    window.dispatchEvent(new Event('pushstate'));
  };

  return { path, navigate };
}
