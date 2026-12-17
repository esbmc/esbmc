typedef int v4si __attribute__((vector_size(16)));
int nondet_int();
struct M
{
  v4si m;
};

int main()
{
  struct M x;
  v4si v = {nondet_int(), 1, 2, 3};
  x.m = v;
  v4si r = x.m;
  __ESBMC_assert(r[0] == 0, "x.m's first lane is nondet");
  return 0;
}
