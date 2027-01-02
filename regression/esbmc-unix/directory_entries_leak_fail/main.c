#include <dirent.h>
int main(void)
{
  DIR *dir = opendir(".");
  return dir ? 1 : 0;
}
