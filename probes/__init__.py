"""Wave A developmental probes.

Each probe is a function that takes a model + an open TraceWriter + a node
spec, runs a measurement pass against the model, and emits developmental
trace events. Probes do not train the model — they only measure.
"""
