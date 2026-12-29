/* #12133: a genuinely misaligned argument is still reported */
typedef struct { short c[16]; } poly;
typedef struct { poly vec[2]; } polyvec;
void add(poly *r, const poly *b)
{
  __ESBMC_requires(r != 0 && b != 0);
  __ESBMC_assigns(*r);
}
void g(polyvec *r, const polyvec *b)
{
  __ESBMC_requires(__ESBMC_is_fresh(r, sizeof(polyvec)));
  __ESBMC_requires(__ESBMC_is_fresh(b, sizeof(polyvec)));
  for (unsigned i = 0; i < 2; i++) add((poly *)((char *)&r->vec[i] + 1), &b->vec[i]);
}
