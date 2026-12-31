struct inner
{
  unsigned int x;
  unsigned short h0, h1;
};
struct port
{
  unsigned int m0, m1;
  unsigned short s0, s1;
  struct inner in;
  unsigned int m2;
};
static struct port ports[1];
unsigned int nondet_uint();

int main()
{
  unsigned int k = nondet_uint();
  __ESBMC_assume(k < sizeof(struct port) / 4);
  /* k == 2 and k == 4 each write two short members with one store. */
  *((unsigned int *)((unsigned long)ports + 4 * k)) = 0x00020001u;
  struct port *p = &ports[0];
  __ESBMC_assert(p->m0 == (k == 0 ? 0x00020001u : 0), "m0");
  __ESBMC_assert(p->m1 == (k == 1 ? 0x00020001u : 0), "m1");
  __ESBMC_assert(p->s0 == (k == 2 ? 1 : 0), "s0");
  __ESBMC_assert(p->s1 == (k == 2 ? 2 : 0), "s1");
  __ESBMC_assert(p->in.x == (k == 3 ? 0x00020001u : 0), "in.x");
  __ESBMC_assert(p->in.h0 == (k == 4 ? 1 : 0), "in.h0");
  __ESBMC_assert(p->in.h1 == (k == 4 ? 2 : 0), "in.h1");
  __ESBMC_assert(p->m2 == (k == 5 ? 0x00020001u : 0), "m2");
  return 0;
}
