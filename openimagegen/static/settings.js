// Enhanced Model Cache Directory Selector
function handleFolderBrowser() {
    const inputElement = document.querySelector('#modelCacheDirectoryInput');
    if (!inputElement) return false;

    // Basic setup for folder browser
    const folderBrowser = document.createElement('div');
    folderBrowser.className = 'folder-browser-container';
    folderBrowser.id = 'folder-browser';

    // Create root directory node
    const rootNode = createFolderNode('/models', '/');

    folderBrowser.addEventListener('click', function(event) {
        if (event.target === folderBrowser) {
            handleFolderNavigation();
        }
    });

    document.body.appendChild(folderBrowser);
    inputElement.style.display = 'none';
    return true;
}

function createFolderNode(relativePath, absolutePath) {
    const node = document.createElement('div');
    node.className = 'folder-node';
    node.dataset.path = relativePath;

    if (relativePath === '/models') {
        // Display the current directory
        node.innerHTML = '<button><span class="path-label">/models</span></button>';
        return node;
    }

    // Create folder node with children for browsing
    const children = [
        {label: 'parent', path: (relativePath.split('/')).slice(-2)},
        {label: 'child', path: relativePath}
    ];

    children.forEach(child => {
        document.body.appendChild(node);
        node.innerHTML += `<button class="folder-node-item" style="cursor:pointer">${child.label}</button>`;
    });

    return node;
}

function handleFolderNavigation() {
    const folderBrowser = document.querySelector('#folder-browser');
    if (!folderBrowser) return false;

    // Get clicked item
    let clickedItem = getClickedItem();

    if (clickedItem === null || !clickItem) {
        clickItem = '/models';
    }

    else {
        const parent = findParent(clickItem);
        if (parent && parent != '/') {
            clickItem = parent;
        } else {
            // Not a child of root
            clickItem = '..';
        }
    }

    updateFolderNavigation(clickItem);

    return true;
}

function getClickedItem() {
    const folderBrowser = document.querySelector('#folder-browser');
    if (!folderBrowser) return null;

    const parentPath = findParent();

    // Find clicked item
    let clickItem = '';

    for (const child of document.querySelectorAll('.folder-node-item')) {
        if (child.getAttribute('onclick') === 'click') {
            return child;
        }
    }

    return null;
}

function updateFolderNavigation(clickPath) {
    const folderBrowser = document.querySelector('#folder-browser');
    if (!folderBrowser) return false;

    // Show directory navigation in the UI
    let currentDirectory = '';

    if (clickPath === '/models') {
        currentDirectory = 'Current Directory: /';
    } else {
        currentDirectory = 'Current Directory: ' + clickPath;
    }

    document.querySelector('#modelCacheDirectoryInput').value = currentDirectory;

    // Update the UI with directory structure
    document.getElementById('current-paths').innerHTML =
         `<p class="folder-browser-current" style="color:#3377ff">${currentDirectory}</p>`;

    return true;
}

// Function to add folder navigation component
function setupFolderNavigation() {
    // Create a new div for the current model cache directory
    const pathLabel = document.createElement('div');
    pathLabel.id = 'path-label';
    pathLabel.style.marginTop = '30px';
    pathLabel.style.fontSize = '14px';

    // Create folder navigation button
    const folderButton = document.createElement('button');
    folderButton.className = 'folder-navigation-button';
    folderButton.textContent = 'Move existing models to a new folder';
    folderButton.onclick = handleFolderNavigation;

    document.body.appendChild(pathLabel);
    document.querySelector('#model-cache-directory').appendChild(folderButton);

    // Add the basic directory structure
    const directoryStructure = `
        <div style="display: inline-block; padding-left: 20px;">
            <h4>Current Paths</h4>
            <p class="folder-browser-current" style="color:#3377ff">/models</p>
            <span class="folder-node">/models</span>
        </div>
    `;

    document.querySelector('#model-cache-directory').appendChild(directoryStructure);

    // Handle user selection
    function handlePathSelection(path) {
        const currentModelCache = settings['settings']['model_cache_dir'];
        const newLocation = path + '/';

        if (confirm('Are you sure this location is valid?')) {
            try {
                window.open('javascript:openImageGen.setCacheDirectory(path);', 'location');
                alert(`Changed ${currentModelCache} to ${newLocation}`);
                console.log(`Updated model cache directory to ${newLocation}`);
                return true;
            } catch (error) {
                alert(error);
            }
        }

        return false;
    }

    // Return a function for the final implementation
    return {
      handleFolderNavigation,
      handlePathSelection,
      setupFolderNavigation: function() { /* ... */ },
    };
}