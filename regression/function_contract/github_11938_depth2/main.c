struct list
{
  int idx;
};
struct item
{
  int v;
  struct list *owner;
};

void rm(struct item *it)
{
  __ESBMC_requires(__ESBMC_is_fresh(it, sizeof(struct item)));
  __ESBMC_requires(__ESBMC_is_fresh(it->owner, sizeof(struct list)));
  __ESBMC_assigns(it->owner, it->owner->idx);
  it->owner->idx = 99;
  it->owner = 0;
}

int main(void)
{
  struct list l = {0};
  struct item i = {0, &l};
  rm(&i);
  return 0;
}
