/* k-induction havocs the object f points to with a call to
 * __ESBMC_havoc_object, which has no symbol without the C library; the data
 * race instrumentation looked the callee up and crashed. */
void *malloc(unsigned long);
int nondet_int(void);

struct file
{
  int pos;
};

void touch(struct file *f)
{
  f->pos = nondet_int();
}

int main(void)
{
  struct file *f = malloc(sizeof(struct file));
  f->pos = 0;
  while (nondet_int())
    touch(f);
  __ESBMC_assert(f->pos == f->pos, "pos");
  return 0;
}
