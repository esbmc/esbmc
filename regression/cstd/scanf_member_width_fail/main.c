#include <stdio.h>

struct record
{
  char name[100];
  int id;
};

int main()
{
  struct record r;
  /* %200s overruns the 100-byte member; the check used to skip a struct. */
  scanf("%200s", r.name);
  return 0;
}
