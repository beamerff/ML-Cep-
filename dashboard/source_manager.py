"""Manage saved runs, with a separate confirmation for disk removal."""
from datetime import datetime
from pathlib import Path
from threading import RLock
import streamlit as st
from experiments import config_for

_lock = RLock()


def deleted_files(root, folder, reference):
    run = folder.parent
    protected = reference.resolve().parent
    if (folder.name != 'results' or run.parent != root or root.resolve()!=root
            or not run.name.startswith('run-') or run.resolve()!=run
            or run.is_junction() or run.is_symlink()
            or run.is_relative_to(protected) or protected.is_relative_to(run)
            or not (run/'deleted').is_file() or (run/'complete').exists()):
        raise ValueError('Only previously deleted experiment folders can be erased.')
    files, dirs = [], []
    # Validate the entire two-level layout before removing even one file.
    for directory in [run, run/'models', run/'results']:
        if not directory.exists():
            continue
        for path in directory.iterdir():
            if path.is_symlink() or path.is_junction() or path.resolve()!=path:
                raise ValueError('Cannot erase a run containing linked paths.')
            if path.is_dir() and path in (run/'models',run/'results'):
                dirs.append(path)
            elif path.is_file():
                if path != run/'deleted':
                    files.append(path)
            else:
                raise ValueError('Unexpected directory structure. No files removed.')
    return files,dirs


def erase(root, folder, reference):
    with _lock:
        files,dirs=deleted_files(root,folder,reference)
        for path in files:
            path.unlink()
        for path in dirs:
            path.rmdir()
        (folder.parent/'deleted').unlink()
        folder.parent.rmdir()


def inventory(root, status):
    items = {}
    markers = sorted(root.glob('run-*/'+status), key=lambda m:m.stat().st_mtime, reverse=True)
    for marker in markers:
        if not marker.is_file() or marker.resolve()!=marker:
            continue
        folder = marker.parent/'results'
        name = config_for(folder)['name']
        date = datetime.fromtimestamp(marker.stat().st_mtime).strftime('%d %b %H:%M:%S')
        items[f'{name} · {date} · {marker.parent.name[4:]}'] = folder
    return items


def change_status(root, folder, restore=False):
    run = folder.parent
    if run.parent != root or not run.name.startswith('run-') or run.resolve()!=run:
        raise ValueError('Only saved experiments can be changed.')
    old,new = ('deleted','complete') if restore else ('complete','deleted')
    marker = run/old
    if not marker.is_file() or marker.is_symlink() or (run/new).exists():
        raise ValueError('This run has changed. Refresh the page.')
    with _lock:
        marker.rename(run/new)


def manage_sources(root, reference):
    if root.is_symlink() or root.is_junction():
        raise ValueError('The runs directory must be a local folder, not a link.')
    root = root.resolve()
    sources = {'Original CEP':reference, **inventory(root,'complete')}
    deleted = inventory(root,'deleted')
    if 'source_notice' in st.session_state:
        st.sidebar.success(st.session_state.pop('source_notice'))
    source = st.sidebar.selectbox('Results source',sources.keys())
    folder = sources[source]
    with st.sidebar:
        if st.button('Delete selected source',disabled=folder==reference,
                     help='Original CEP is protected. Deleted runs can be restored.'):
            st.session_state.pending_delete = folder
        if st.session_state.get('pending_delete') != folder:
            st.session_state.pop('pending_delete',None)
        if folder!=reference and st.session_state.get('pending_delete')==folder:
            st.warning('Remove this run from all dashboards? Its files will stay on disk for recovery.')
            st.text(source)
            yes,no=st.columns(2)
            if no.button('Cancel'):
                st.session_state.pop('pending_delete')
                st.rerun()
            if yes.button('Delete',type='primary'):
                try:
                    change_status(root,folder)
                except (OSError,ValueError) as error:
                    st.error(str(error))
                else:
                    st.session_state.pop('pending_delete')
                    st.session_state.source_notice='Removed. Use Deleted sources to restore it.'
                    st.rerun()
        if deleted:
            with st.expander(f'Deleted sources ({len(deleted)})'):
                target=st.selectbox('Deleted experiment',list(deleted))
                selected=deleted[target]
                run_id=selected.parent.name
                if st.button('Restore source'):
                    try:
                        change_status(root,deleted[target],restore=True)
                    except (OSError,ValueError) as error:
                        st.error(str(error))
                    else:
                        st.session_state.source_notice='Restored to Results source.'
                        st.rerun()
                try:
                    files,_=deleted_files(root,selected,reference)
                    size=sum(p.stat().st_size for p in files)
                    st.caption(f'Run files · {size/1048576:.2f} MiB')
                    if st.button('Permanently delete…',key='erase_'+run_id):
                        st.session_state.pending_erase=selected
                    if st.session_state.get('pending_erase')==selected:
                        st.error('This permanently erases all files in this run, including models and predictions. It cannot be undone.')
                        st.text(target)
                        if st.button('Cancel permanent deletion'):
                            st.session_state.pop('pending_erase')
                            st.rerun()
                        if st.button('Erase from disk',type='primary',key='confirm_'+run_id):
                            erase(root,selected,reference)
                            st.session_state.pop('pending_erase')
                            st.session_state.source_notice=f'Permanently deleted {run_id} ({size/1048576:.2f} MiB).'
                            st.rerun()
                    else:
                        st.session_state.pop('pending_erase',None)
                except (OSError,ValueError) as error:
                    st.error(str(error))
    return sources,source
