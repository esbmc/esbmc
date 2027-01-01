/* The clause names g.end.v, a field of a field of a global struct, and the
 * body writes only that. g.n and g.end.w are untouched (#11939). */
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
}
int main(void)
{
  set_end();
  return 0;
}
