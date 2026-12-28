// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma push_macro("HS_TABLE")
#pragma push_macro("HS_TABLE8")
#pragma push_macro("HS_TABLE16")
#pragma push_macro("HS_STATE")
#undef HS_TABLE
#undef HS_TABLE8
#undef HS_TABLE16
#undef HS_STATE
#define HS_TABLE(T, name) pass.table(t.name, name, #name);
#define HS_TABLE8(name) pass.table(t.name, name, #name);
#define HS_TABLE16(name) pass.table(t.name, name, #name);
#define HS_STATE(T, name) pass.state(t.name, name);
