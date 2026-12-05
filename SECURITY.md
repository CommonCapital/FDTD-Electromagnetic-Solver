# Security Policy

This is a scientific simulation library with no network services, authentication or
stored user data. The Streamlit app runs locally and reads no files from users.
The compiled extension validates array shapes, dtypes and contiguity before
touching memory.

If you still find a security problem (for example, an out-of-bounds access in the
C++ kernels, unsafe deserialisation of config files or a vulnerable pinned
dependency), please report it privately through the repository's
[private vulnerability reporting](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver/security/advisories/new) rather than a
public issue. Expect an acknowledgement within a week.

Supported version: the latest release on the default branch.
