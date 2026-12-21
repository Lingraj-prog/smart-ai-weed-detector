create extension if not exists pgcrypto;

create table if not exists public.weed_scans (
  id text primary key,
  user_id uuid not null references auth.users(id) on delete cascade,
  created_at timestamptz not null default now(),
  lat double precision not null,
  lng double precision not null,
  accuracy_m integer,
  section integer,
  weed_count integer,
  crop_count integer,
  verdict text,
  source text
);

alter table public.weed_scans enable row level security;

drop policy if exists "Users can insert own scan locations" on public.weed_scans;
create policy "Users can insert own scan locations"
on public.weed_scans
for insert
to authenticated
with check (auth.uid() = user_id);

drop policy if exists "Users can read own scan locations" on public.weed_scans;
create policy "Users can read own scan locations"
on public.weed_scans
for select
to authenticated
using (auth.uid() = user_id);

drop policy if exists "Users can delete own scan locations" on public.weed_scans;
create policy "Users can delete own scan locations"
on public.weed_scans
for delete
to authenticated
using (auth.uid() = user_id);
