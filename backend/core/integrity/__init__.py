"""Document integrity checks.

These checks are *not* about validating the truthfulness of the content.
They focus on technical integrity signals and metadata, to support an
instructory-style process (AML / audit) where it's useful to understand whether
documents show traces of later edits, conversions, or re-saves.
"""

from .document_integrity import build_case_document_integrity_report
