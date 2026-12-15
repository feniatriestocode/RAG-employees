"""Streamlit front end for the Policy Query API.

The UI is a thin client: it only talks to the REST API over HTTP and never imports the
backend, so it can be deployed, scaled or replaced (e.g. by React) on its own.
"""
