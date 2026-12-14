import React, { createContext, useContext, useEffect, useRef, useState } from "react";
import { X } from "lucide-react";

const OpenPDFPage = createContext(null);

export function pdfPageUrl(id, page) {
  return "/api/documents/" + id + "/pages/" + page + "/image";
}

export function PDFPageLink({ id, page, pageTitle, children, ...props }) {
  const open = useContext(OpenPDFPage);
  const href = pdfPageUrl(id, page);
  return (
    <a {...props} href={href} onClick={(event) => {
      event.preventDefault();
      open({ href, page, pageTitle, trigger: event.currentTarget });
    }}>{children}</a>
  );
}

function PageDialog({ source, dismiss }) {
  const dialog = useRef(null);
  const [imageState, setImageState] = useState("loading");
  useEffect(() => {
    dialog.current.showModal();
  }, []);

  return (
    <dialog ref={dialog} className="pdf-page-dialog" aria-labelledby="pdf-page-viewer-title"
      onClose={() => {
        dismiss();
        if (source.trigger.isConnected) source.trigger.focus({ preventScroll: true });
      }}>
      <div className="pdf-page-toolbar">
        <h2 id="pdf-page-viewer-title">PDF page {source.page}{source.pageTitle ? " · " + source.pageTitle : ""}</h2>
        <button type="button" autoFocus aria-label="Close PDF page" onClick={() => dialog.current.close()}>
          <X size={24} aria-hidden="true" />
        </button>
      </div>
      <div className="pdf-page-image">
        {imageState === "loading" && <p role="status">Loading PDF page…</p>}
        {imageState === "error" ? <p role="alert">Could not load this PDF page.</p> :
          <img src={source.href} alt={"Original PDF page " + source.page}
            onLoad={() => setImageState("ready")} onError={() => setImageState("error")} />}
      </div>
    </dialog>
  );
}

export function PDFPageViewer({ children }) {
  const [source, setSource] = useState(null);
  return (
    <OpenPDFPage.Provider value={setSource}>
      {children}
      {source && <PageDialog source={source} dismiss={() => setSource(null)} />}
    </OpenPDFPage.Provider>
  );
}
