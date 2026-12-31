#include <assert.h>
#include <pthread.h>
#include <dirent.h>

int main(void)
{
  struct dirent d;
  d.d_name[0] = 'a';
  assert(d.d_name[0] == 'b');
}
