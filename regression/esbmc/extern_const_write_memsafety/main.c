extern void *malloc(unsigned long);
extern void free(void *);
struct st
{
  int a;
};
extern struct st *const g;
int main(void)
{
  void *p = malloc(sizeof(struct st));
  if (!p)
    return 0;
  *((struct st **)&g) = (struct st *)p;
  g->a = 1;
  free((void *)g);
  return 0;
}
