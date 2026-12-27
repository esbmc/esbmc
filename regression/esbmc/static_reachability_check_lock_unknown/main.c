void reach_error(void) { __ESBMC_assert(0, "reach_error"); }
int nondet_int(void);
void *malloc(unsigned long);

struct dev { struct dev *next; int count; };

static int ldv_lock = 1;
static void lock(void)   { if (ldv_lock != 1) reach_error(); ldv_lock = 2; }
static void unlock(void) { if (ldv_lock != 2) reach_error(); ldv_lock = 1; }

int main(void)
{
  struct dev *head = 0;
  while (nondet_int())
  {
    struct dev *d = malloc(sizeof(struct dev));
    if (!d)
      continue;
    d->next = head;
    head = d;
    lock();
    for (struct dev *p = head; p; p = p->next)
      p->count = 0;
    if (nondet_int())
      unlock();
  }
  if (ldv_lock != 1)
    reach_error();
  return 0;
}
