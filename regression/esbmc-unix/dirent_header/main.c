#include <assert.h>
#include <dirent.h>
#include <pthread.h>

int main(void)
{
  struct dirent d;
  d.d_name[0] = 'a';
  assert(d.d_name[0] == 'a');
}
