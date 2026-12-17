/* GitHub #9000 item 5: the body stores a + 1 in the member the ensures says
 * holds a. */
struct P
{
  int x, y;
};

P mk(int a)
{
  __ESBMC_ensures(__ESBMC_return_value.x == a);
  P p;
  p.x = a + 1;
  p.y = 0;
  return p;
}
