import textwrap
import streamlit as st
import streamlit.components.v1 as components

s1 = textwrap.dedent("""
<div class="engine-console-card" style="background: #080F1C; border: 1px solid #22D3EE; padding: 16px; color: #22D3EE;">
    <b>FRAUD DETECTION ENGINE</b>
    <div>[1/6] Validating inputs</div>
</div>
""").strip()

assert not s1.startswith(" ")
assert not s1.startswith("\t")
assert s1.startswith("<div")
print("Dedent test passed: starts exactly with '<div'")

