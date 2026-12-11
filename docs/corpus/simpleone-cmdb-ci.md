# CMDB and configuration items (public ITSM concepts)

A **configuration management database (CMDB)** stores **configuration items (CIs)** — tracked components of the IT environment such as servers, applications, network devices, and business services.

Each CI usually has: name, class/type, status (for example Installed, In Maintenance, Retired), owner or support group, and relationships to other CIs (Runs on, Depends on, Connected to). Relationship maps help impact analysis during incidents and changes.

Discovery tools or manual imports keep CI data current. Stale CMDB data leads to wrong assignments and failed impact assessments. When linking an incident or change to a CI, operators can see upstream/downstream services that may be affected.

Public ITSM products (including SimpleOne CMDB help topics) describe CI classes, relationship types, and how records connect to incidents, problems, and changes.
