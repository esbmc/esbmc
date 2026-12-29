// Issue #5230: a loop writes elements of a heap object through dest, which
// keeps one value. The inductive step havocs the object dest points to whole
// (#9788) and proves the program; naming the heap object as a symbol instead
// would be the unsound generalisation #5027 documents.
#include <stdlib.h>
extern unsigned char nondet_uchar(void);

int main(void)
{
  unsigned char (*dest)[8] = malloc(8); // dest points to a heap object
  __ESBMC_assume(dest != 0);

  for (int i = 0; i < 8; i++)
    (*dest)[i] = nondet_uchar(); // index through a pointer to a dynamic object

  return 0;
}
