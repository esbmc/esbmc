/* The copy of a struct split by --scalarize-structs keeps its padding, whose
 * bytes hold any value. */
struct s
{
  char x;
  int y;
};

int main(void)
{
  struct s a, b;
  a.x = 1;
  a.y = 2;
  b = a;
  unsigned char *p = (unsigned char *)&b;
  __ESBMC_assert(p[1] == 0, "padding byte");
  return 0;
}
