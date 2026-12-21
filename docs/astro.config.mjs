import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';
import starlightPydocs, { pydocsSidebarGroup } from 'starlight-pydocs';

const repo = 'AelarLiadon/CrochetSim';

export default defineConfig({
  site: 'https://aelarliadon.github.io',
  base: '/CrochetSim',
  integrations: [
    starlight({
      title: 'CrochetSim',
      description: 'Documentation for CrochetSim: Simulate crochet patterns in 3D space.',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: `https://github.com/${repo}`,
        },
      ],
      editLink: {
        baseUrl: `https://github.com/${repo}/edit/main/docs/`,
      },
      customCss: ['./src/styles/custom.css'],
      plugins: [
        starlightPydocs({
          packages: [
            {
              name: 'crochetsim',
              search: ['../src'],
              docstringStyle: 'auto',
            },
          ],
        }),
      ],
      sidebar: [
        { label: 'Home', link: '/' },
        { label: 'Live demo', link: '/demo/' },
        { label: 'API reference', items: [pydocsSidebarGroup] },
      ],
    }),
  ],
});
