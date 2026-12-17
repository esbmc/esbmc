/* GitHub #9000 item 5: in C++, an ensures can read a member of a returned
 * struct through __ESBMC_return_value. */
struct P
{
  int x, y;
};

P mk(int a)
{
  __ESBMC_ensures(__ESBMC_return_value.x == a);
  P p;
  p.x = a;
  p.y = 0;
  return p;
}
