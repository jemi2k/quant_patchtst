"""Optional custom-data workflow. Lazy imports also isolate the legacy DIB worker."""
def __getattr__(name):
    from importlib import import_module
    modules={"prepare":"prepare","train":"fit","export":"exporter","example":"example"}
    if name not in modules:raise AttributeError(name)
    value=getattr(import_module("."+modules[name],__name__),name)
    globals()[name]=value
    return value
