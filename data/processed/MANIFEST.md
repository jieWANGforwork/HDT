# Replay buffers by configuration

Paths in the table are relative to `data/processed/`. Each YAML file sets
`data.root` and the training filename in `data.expected_train`. Set
`data.expected_test` to override the dataset's default test file.

| Config | Train replay buffer | Test replay buffer |
| --- | --- | --- |
| `configs/experiments/reddit_main.yaml` | `reddit/train_test/train_session_df_replay_buffer_nov2_user.df` | `reddit/train_test/test_session_df_replay_buffer_nov2_users_h.df` |
| `configs/experiments/inter_only_ablation.yaml` | `reddit/train_test/train_session_df_replay_buffer_nov1_user.df` | Dataset default |
| `configs/experiments/xing_main.yaml` | `xing/train_session_df_replay_buffer_nov.df` | `xing/test_session_df_replay_buffer.df` |
| `configs/experiments/lastfm_main.yaml` | `lfm/train_test/train_session_df_replay_buffer_nov_users.df` | `lfm/train_test/test_session_df_replay_buffer_nov_users_h.df` |
| `configs/experiments/lastfm_album_main.yaml` | `lfmalbum/train_test/train_session_df_replay_buffer_nov3_user.df` | `lfmalbum/train_test/test_session_df_replay_buffer_nov_users_h3.df` |



For a different layout, update the paths in the corresponding
[experiment configuration](../../configs/experiments).
