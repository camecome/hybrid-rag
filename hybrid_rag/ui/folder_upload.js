(() => {
  if (window.hybridRagFolderUploadInstalled) return;

  // Streamlit 1.68 uses webkitRelativePath, but its dropzone puts dropped
  // directory paths in relativePath. Preserve that path in the multipart upload.
  const append = FormData.prototype.append;
  FormData.prototype.append = function (name, value, ...filename) {
    if (
      value instanceof File &&
      !value.webkitRelativePath &&
      typeof value.relativePath === "string" &&
      filename[0] === value.name
    ) {
      const path = value.relativePath.replace(/^\.?\//, "");
      if (path.includes("/")) filename = [path];
    }
    return append.call(this, name, value, ...filename);
  };
  window.hybridRagFolderUploadInstalled = true;
})();
