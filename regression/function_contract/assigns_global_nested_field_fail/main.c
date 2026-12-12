/* The clause names g.end.v; the body also writes g.end.w. */
struct item
{
  int v;
  int w;
};
struct list
{
  int n;
  struct item end;
};
struct list g;
void set_end(void)
{
  __ESBMC_assigns(g.end.v);
  g.end.v = 1;
  g.end.w = 2;
}
int main(void)
{
  set_end();
  return 0;
}
